"""Per-sample feature attributions for sklearn Pipelines (final step named 'clf').

Methods:
* LogisticRegression: exact linear attribution ``coef * (x - background_mean)`` in log-odds space. This is
  identical to ``shap.LinearExplainer`` (interventional, independent features); the background mean is the
  training mean of the transformed features, which is 0 after a StandardScaler(with_mean=True) or is
  computed from ``entry.explanation['background_file']`` (raw training rows) otherwise.
* Tree models: ``shap.TreeExplainer`` on the transformed row. XGBoost/LightGBM/GradientBoosting explain the
  raw log-odds margin; RandomForest-style models are explained in probability space.

Every result is checked for additivity (base + sum(contributions) == model output). If the check fails, or the
pipeline structure is unsupported, ``supported=False`` with a reason is returned. Nothing is invented.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oncoomics.prediction.schemas import DISCLAIMER, Explanation

LIMITATIONS = [
    "Attributions describe how this specific model combined its inputs for this sample. They are associative, not causal.",
    "They are specific to this model and its training data. Another model could attribute the same sample differently.",
    "Correlated features share credit unpredictably, so a single feature's contribution can be misleading.",
    "Contributions are not biological mechanisms and must not be read as evidence that a gene or locus drives disease.",
]
ATOL = 1e-4


def _get(entry: Any, name: str, default: Any = None) -> Any:
    return entry.get(name, default) if isinstance(entry, dict) else getattr(entry, name, default)


def _unsupported(reason: str) -> Explanation:
    return Explanation(supported=False, method=None, reason=reason, base_value=None, features=[],
                       output_space="none", limitations=list(LIMITATIONS))


def _track_names(steps: list[tuple[str, Any]], names: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Push a (1, n) array through the pre-classifier steps, tracking feature names. Raises ValueError."""
    for step_name, tr in steps:
        if tr in (None, "passthrough"):
            continue
        out = tr.transform(x)
        out = out.toarray() if hasattr(out, "toarray") else np.asarray(out)
        if hasattr(tr, "get_support"):
            mask = np.asarray(tr.get_support())
            if mask.shape[0] != names.shape[0] or mask.sum() != out.shape[1]:
                raise ValueError(f"step '{step_name}' selection mask inconsistent with its output")
            names = names[mask]
        elif out.shape[1] != names.shape[0]:
            raise ValueError(f"step '{step_name}' changes the feature count without get_support(); cannot map names")
        x = out
    return names, x


def _background_mean(entry: Any, pipeline: Any, pre_steps, names_in: np.ndarray, base_dir) -> np.ndarray | None:
    """Training mean in the final transformed space, or None if unavailable."""
    cfg = _get(entry, "explanation") or {}
    bf = cfg.get("background_file")
    if bf:
        p = Path(bf)
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        if p.is_file():
            bg = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, index_col=0)
            bg = bg.reindex(columns=list(pipeline_features(pipeline, bg)))
            x = bg.to_numpy(dtype=float)
            _, xt = _track_names(pre_steps, np.array(bg.columns, dtype=object), x)
            return xt.mean(axis=0)
    for _, tr in reversed(pre_steps):
        if tr in (None, "passthrough"):
            continue
        if type(tr).__name__ == "StandardScaler" and getattr(tr, "with_mean", False):
            return np.zeros(len(tr.mean_))
        break
    return None


def pipeline_features(pipeline: Any, df: pd.DataFrame) -> list[str]:
    names = getattr(pipeline, "feature_names_in_", None)
    return list(names) if names is not None else list(df.columns)


def _float_or_none(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


def explain_full(entry: Any, row_frame: pd.DataFrame, pipeline: Any = None, features: list[str] | None = None,
                 base_dir: Path | None = None) -> tuple[Explanation, dict | None]:
    """Return (Explanation limited to nothing, full detail dict). Detail has all contributions and model output."""
    if pipeline is None or features is None:
        from oncoomics.prediction import model_loader
        pipeline, features = model_loader.load_pipeline(entry)
    if len(row_frame) != 1:
        return _unsupported("Explanations are computed for exactly one sample at a time."), None
    steps = getattr(pipeline, "steps", None)
    if not steps or steps[-1][0] != "clf":
        return _unsupported("Pipeline has no final step named 'clf'; only sklearn Pipelines are supported."), None
    missing = [f for f in features if f not in row_frame.columns]
    if missing:
        return _unsupported(f"Row is missing {len(missing)} required features."), None
    raw = row_frame[features].to_numpy(dtype=float)
    clf = steps[-1][1]
    pre = steps[:-1]
    try:
        names, xt = _track_names(pre, np.array(features, dtype=object), raw)
    except Exception as exc:  # noqa: BLE001
        return _unsupported(f"Could not trace features through the pipeline: {exc}"), None

    classes = list(getattr(pipeline, "classes_", [0, 1]))
    pos = int(_get(entry, "positive_class", 1))
    if pos not in classes or len(classes) != 2:
        return _unsupported("Only binary classifiers are supported."), None
    sign = 1.0 if classes.index(pos) == 1 else -1.0

    cname = type(clf).__name__
    try:
        if cname == "LogisticRegression":
            bg = _background_mean(entry, pipeline, pre, names, base_dir)
            if bg is None:
                return _unsupported("No training background available (needs a StandardScaler step or "
                                    "entry.explanation['background_file'])."), None
            coef = np.asarray(clf.coef_, dtype=float).reshape(-1)
            if coef.shape[0] != xt.shape[1]:
                return _unsupported("Classifier coefficient count does not match transformed features."), None
            contrib = coef * (xt[0] - bg)
            base = float(clf.intercept_[0] + coef @ bg)
            output = float(clf.decision_function(xt)[0])
            method = "linear_exact: coef * (x - training mean), equals shap.LinearExplainer (interventional)"
            space = "log-odds"
        elif cname in {"XGBClassifier", "LGBMClassifier", "RandomForestClassifier", "GradientBoostingClassifier",
                       "ExtraTreesClassifier"}:
            import shap

            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(xt)
            ev = np.asarray(explainer.expected_value).reshape(-1)
            if isinstance(sv, list):
                sv = np.asarray(sv[-1]) if len(sv) > 1 else np.asarray(sv[0])
                ev = ev[-1:]
            sv = np.asarray(sv)
            if sv.ndim == 3:  # (n, features, classes)
                sv = sv[:, :, -1]
                ev = ev[-1:]
            contrib = sv[0].astype(float)
            base = float(ev[-1])
            if cname in {"RandomForestClassifier", "ExtraTreesClassifier"}:
                output = float(clf.predict_proba(xt)[0, -1])
                space = "probability"
            else:
                output = float(clf.decision_function(xt)[0])
                space = "log-odds"
            method = f"shap.TreeExplainer on {cname}"
        else:
            return _unsupported(f"Classifier '{cname}' is not supported for explanation."), None
    except Exception as exc:  # noqa: BLE001
        return _unsupported(f"Explanation failed: {type(exc).__name__}: {exc}"), None

    if abs(base + contrib.sum() - output) > max(ATOL, 1e-3 * abs(output)):
        return _unsupported(
            f"Additivity check failed (base+sum={base + contrib.sum():.5f} vs model output {output:.5f}); "
            "explanation withheld."), None

    # Orient toward the positive class.
    contrib, base, output = sign * contrib, sign * base, sign * output
    original = row_frame[features].iloc[0]
    detail = {"names": [str(n) for n in names], "contributions": contrib, "base_value": base,
              "model_output": output, "output_space": space}
    order = np.argsort(-np.abs(contrib))
    return Explanation(supported=True, method=method, reason=None, base_value=base, features=[], output_space=space,
                       limitations=list(LIMITATIONS), model_output=float(output)), {**detail, "order": order, "original": original}


def explain_sample(entry: Any, row_frame: pd.DataFrame, top_k: int = 15, pipeline: Any = None,
                   features: list[str] | None = None, base_dir: Path | None = None) -> Explanation:
    exp, detail = explain_full(entry, row_frame, pipeline, features, base_dir)
    if detail is None:
        return exp
    contrib, names, original = detail["contributions"], detail["names"], detail["original"]
    top = detail["order"][: max(0, int(top_k))]
    exp.features = [
        {
            "feature": names[i],
            "value": _float_or_none(original.get(names[i])),
            "contribution": float(contrib[i]),
            "magnitude": float(abs(contrib[i])),
            "direction": "toward_positive" if contrib[i] >= 0 else "toward_negative",
        }
        for i in top
    ]
    exp.other_contribution = float(contrib.sum() - sum(f["contribution"] for f in exp.features))
    exp.model_output = detail["model_output"]
    return exp


def explanation_to_csv(exp: Explanation, entry: Any, sample_label: str) -> bytes:
    """CSV bytes for one explanation: disclaimer, provenance and limitations as '# ' lines, then
    feature, contribution, magnitude and direction. Feature values are not written, matching the
    batch export, which never includes raw inputs. Read back with ``pd.read_csv(..., comment="#")``.
    """
    import csv
    import io

    art = _get(entry, "artifact") or {}
    meta = [
        exp.disclaimer or DISCLAIMER,
        f"sample: {sample_label}",
        f"model_id: {_get(entry, 'model_id')}; model_version: {_get(entry, 'model_version')}; "
        f"artifact_sha256: {art.get('sha256')}; eligibility: {_get(entry, 'eligibility')}",
        f"method: {exp.method}; output_space: {exp.output_space}; base_value: {exp.base_value}; "
        f"model_output: {exp.model_output}; other_contribution: {exp.other_contribution}",
        *[f"limitation: {item}" for item in (exp.limitations or [])],
    ]
    buf = io.StringIO()
    for line in meta:
        buf.write("# " + " ".join(str(line).splitlines()) + "\n")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["feature", "contribution", "magnitude", "direction"])
    for f in exp.features:
        w.writerow([f["feature"], f["contribution"], f.get("magnitude", abs(f["contribution"])), f["direction"]])
    return buf.getvalue().encode("utf-8")
