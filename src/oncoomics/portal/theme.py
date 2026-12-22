"""Visual system for the Streamlit portal: palette, CSS, chart theme, small components.

Streamlit's own theme lives in `.streamlit/config.toml`. This module holds only what
that file cannot express: a few layout rules, status badges and the matplotlib theme.
Presentation only. Nothing here reads, filters or transforms research results.
"""

from __future__ import annotations

from html import escape
from typing import Iterable

import streamlit as st
from cycler import cycler

# Palette -------------------------------------------------------------------
IVORY = "#FCF6EE"        # application background
NAVY = "#18206F"         # headings, navigation, primary series
CORAL = "#D88373"        # emphasis, active indicator, secondary series
RED = "#BD1E1E"         # critical notices only
PERIWINKLE = "#5D77D5"   # extra chart series only when needed
WHITE = "#FFFFFF"        # content surfaces
BORDER = "#E8E2DA"       # borders and dividers
CHARCOAL = "#252525"     # body text
MUTED = "#77736E"        # secondary text
MUTED_TEXT = "#66625D"   # secondary text at small sizes (AA on ivory and white)
CORAL_TEXT = "#8A3F30"   # coral darkened for text (AA on ivory and white)
SURFACE_ALT = "#F3EDE4"  # table headers, code, quiet fills
BASELINE = "#B9B2A8"     # neutral series for reference or comparison bars

CSS = f"""
<style>
:root {{
  --ox-navy: {NAVY}; --ox-coral: {CORAL}; --ox-red: {RED}; --ox-border: {BORDER};
  --ox-muted: {MUTED_TEXT}; --ox-alt: {SURFACE_ALT}; --ox-coral-text: {CORAL_TEXT};
}}
[data-testid="stMainBlockContainer"] {{ max-width: 1180px; }}
h1, h2, h3 {{ color: var(--ox-navy); letter-spacing: -0.01em; }}
[data-testid="stCaptionContainer"] {{ color: var(--ox-muted); }}

/* Tabs act as the section navigation. */
[data-baseweb="tab-list"] {{ gap: 0.25rem; border-bottom: 1px solid var(--ox-border); }}
[data-baseweb="tab-highlight"] {{ background-color: var(--ox-coral); height: 3px; }}
[data-baseweb="tab-border"] {{ background-color: transparent; }}
button[role="tab"] p {{ font-weight: 600; color: var(--ox-muted); }}
button[role="tab"][aria-selected="true"] p {{ color: var(--ox-navy); }}

/* Metrics: ruled, not boxed. Tabular numerals keep digits aligned. */
[data-testid="stMetric"] {{ border-top: 2px solid var(--ox-navy); padding-top: 0.5rem; }}
[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; }}
[data-testid="stMetricLabel"] p {{ color: var(--ox-muted); font-weight: 600; }}

[data-testid="stDataFrame"] {{ border: 1px solid var(--ox-border); border-radius: 4px; }}
[data-testid="stExpander"] details {{ border: 1px solid var(--ox-border); border-radius: 4px;
  background: {WHITE}; }}
[data-testid="stImage"] img {{ background: {WHITE}; border: 1px solid var(--ox-border);
  border-radius: 4px; }}
[data-testid="stPyplot"] img, [data-testid="stImage"] img {{ max-width: 100%; height: auto; }}

/* Components rendered by this module. */
.ox-eyebrow {{ font-size: 0.75rem; font-weight: 700; letter-spacing: 0.12em;
  text-transform: uppercase; color: var(--ox-coral-text); margin: 0 0 0.25rem; }}
.ox-title {{ font-size: 2.1rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.15;
  color: var(--ox-navy); margin: 0; }}
.ox-lede {{ font-size: 1.02rem; line-height: 1.55; color: {CHARCOAL}; max-width: 62rem;
  margin: 0.5rem 0 0.9rem; }}
.ox-notice {{ border-left: 4px solid {RED}; background: {WHITE}; border-radius: 0 4px 4px 0;
  padding: 0.55rem 0.9rem; margin: 0 0 1rem; font-size: 0.92rem; color: {CHARCOAL}; }}
.ox-notice b {{ color: {RED}; }}
.ox-notice.caution {{ border-left-color: var(--ox-coral); }}
.ox-notice.caution b {{ color: var(--ox-coral-text); }}
.ox-notice.info {{ border-left-color: var(--ox-navy); }}
.ox-notice.info b {{ color: var(--ox-navy); }}

.ox-hero {{ border-bottom: 1px solid var(--ox-border); padding: 0.25rem 0 1rem; margin-bottom: 1rem; }}
.ox-hero .ox-title {{ font-size: 1.9rem; max-width: 52rem; }}
.ox-hero .ox-lede {{ max-width: 52rem; }}
.ox-hero .ox-meta {{ display: flex; flex-wrap: wrap; gap: 0.5rem 0.75rem; align-items: center;
  font-size: 0.82rem; color: var(--ox-muted); }}
.ox-hero::before {{ content: ""; display: block; width: 2.5rem; height: 3px;
  background: var(--ox-coral); margin-bottom: 0.75rem; }}

.ox-card {{ background: {WHITE}; border: 1px solid var(--ox-border); border-radius: 4px;
  padding: 0.75rem 1rem; margin: 0 0 0.75rem; }}
.ox-card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.25rem 0.75rem;
  align-items: baseline; }}
.ox-card-head b {{ color: var(--ox-navy); font-size: 1rem; }}
.ox-kv {{ display: grid; grid-template-columns: max-content 1fr; gap: 0.2rem 1rem; margin: 0.5rem 0 0;
  font-size: 0.86rem; }}
.ox-kv dt {{ color: var(--ox-muted); font-weight: 600; }}
.ox-kv dd {{ margin: 0; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }}
.ox-kv code {{ font-size: 0.82rem; }}
.ox-card p.ox-note {{ margin: 0.5rem 0 0; font-size: 0.86rem; color: var(--ox-muted); }}
.ox-empty {{ border: 1px dashed #B9B2A8; border-radius: 4px; padding: 0.9rem 1rem; margin: 0.5rem 0 1rem;
  color: var(--ox-muted); font-size: 0.9rem; background: transparent; }}
.ox-empty b {{ color: {CHARCOAL}; }}
.ox-rule {{ border: 0; border-top: 1px solid var(--ox-border); margin: 2rem 0 0.5rem; }}
.ox-section {{ margin: 1.6rem 0 0.2rem; padding-top: 0.9rem; border-top: 1px solid var(--ox-border); }}
.ox-section h3 {{ margin: 0; padding: 0; font-size: 1.2rem; }}
.ox-section p {{ margin: 0.2rem 0 0; font-size: 0.9rem; color: var(--ox-muted); }}

.ox-badge {{ display: inline-block; padding: 0.08rem 0.5rem; font-size: 0.72rem; font-weight: 700;
  letter-spacing: 0.04em; text-transform: uppercase; border-radius: 3px; border: 1px solid;
  white-space: nowrap; vertical-align: middle; }}
.ox-badge.evaluated {{ color: var(--ox-navy); border-color: var(--ox-navy); background: {WHITE}; }}
.ox-badge.exploratory {{ color: var(--ox-coral-text); border-color: var(--ox-coral); background: #F8E8E3; }}
.ox-badge.unavailable {{ color: var(--ox-muted); border-color: #B9B2A8; border-style: dashed;
  background: transparent; }}
.ox-badge.not-run {{ color: var(--ox-muted); border-color: #B9B2A8; border-style: dashed;
  background: repeating-linear-gradient(135deg, transparent 0 4px, {SURFACE_ALT} 4px 8px); }}
.ox-badge.critical {{ color: {RED}; border-color: {RED}; background: #F7E3E1; }}
.ox-badge.neutral {{ color: {CHARCOAL}; border-color: var(--ox-border); background: {SURFACE_ALT}; }}

.ox-stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 1.25rem; margin: 0.5rem 0 0.75rem; }}
.ox-stat {{ border-top: 2px solid var(--ox-navy); padding-top: 0.45rem; }}
.ox-stat .v {{ font-size: 1.6rem; font-weight: 700; color: var(--ox-navy);
  font-variant-numeric: tabular-nums; line-height: 1.2; overflow-wrap: anywhere; }}
.ox-stat .l {{ font-size: 0.82rem; font-weight: 600; color: var(--ox-muted); }}
.ox-stat .n {{ font-size: 0.78rem; color: var(--ox-muted); margin-top: 0.1rem; }}

.ox-group {{ background: {WHITE}; border: 1px solid var(--ox-border); border-top: 3px solid var(--ox-navy);
  border-radius: 4px; padding: 0.8rem 1rem 0.9rem; height: 100%; }}
.ox-group.exploratory {{ border-top-color: var(--ox-coral); }}
.ox-group.unavailable {{ border-top-color: #B9B2A8; }}
.ox-group h4 {{ margin: 0.4rem 0 0.15rem; font-size: 1rem; color: var(--ox-navy); }}
.ox-group p {{ margin: 0 0 0.5rem; font-size: 0.84rem; color: var(--ox-muted); }}
.ox-group ul {{ margin: 0; padding-left: 1.1rem; font-size: 0.88rem; line-height: 1.5; }}

.ox-defs {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
.ox-defs th {{ text-align: left; background: {SURFACE_ALT}; color: var(--ox-navy);
  font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }}
.ox-defs th, .ox-defs td {{ padding: 0.45rem 0.7rem; border-bottom: 1px solid var(--ox-border);
  vertical-align: top; }}
.ox-defs td:first-child {{ white-space: nowrap; font-weight: 600; }}
.ox-defs-wrap {{ overflow-x: auto; background: {WHITE}; border: 1px solid var(--ox-border);
  border-radius: 4px; }}

.ox-normals {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 0.5rem 0; }}
.ox-normals span {{ width: 22px; height: 22px; border-radius: 50%; box-sizing: border-box;
  border: 2px solid var(--ox-coral); background: {WHITE}; }}
.ox-normals span.hit {{ background: var(--ox-navy); border-color: var(--ox-navy); }}
.ox-normals span:not(.hit)::after {{ content: "×"; display: block; text-align: center; line-height: 18px;
  color: var(--ox-coral-text); font-weight: 700; }}
.ox-stats + .ox-stats {{ margin-top: 1.5rem; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{ color: var(--ox-muted); opacity: 1; }}

.ox-side-brand {{ font-size: 1.25rem; font-weight: 700; color: var(--ox-navy);
  letter-spacing: -0.01em; margin: 0; }}
.ox-side-sub {{ font-size: 0.82rem; color: var(--ox-muted); margin: 0.1rem 0 0.9rem; }}
.ox-side-h {{ font-size: 0.72rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--ox-muted); margin: 1.1rem 0 0.4rem; }}
.ox-side-row {{ font-size: 0.85rem; margin: 0.3rem 0; line-height: 1.4; }}


/* Storytelling components. */
.ox-flow {{ display: flex; flex-wrap: wrap; gap: 0; margin: 0.6rem 0 1rem; counter-reset: step; }}
.ox-flow .step {{ flex: 1 1 150px; min-width: 140px; position: relative; padding: 0.65rem 1.4rem 0.7rem 0.9rem;
  background: {WHITE}; border: 1px solid var(--ox-border); border-left: 0; }}
.ox-flow .step:first-child {{ border-left: 1px solid var(--ox-border); border-radius: 4px 0 0 4px; }}
.ox-flow .step:last-child {{ border-radius: 0 4px 4px 0; }}
.ox-flow .step:not(:last-child)::after {{ content: "→"; position: absolute; right: 0.35rem; top: 0.6rem;
  color: var(--ox-coral-text); font-weight: 700; }}
.ox-flow .k {{ font-size: 0.7rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--ox-coral-text); }}
.ox-flow .t {{ font-weight: 700; color: var(--ox-navy); font-size: 0.95rem; margin: 0.1rem 0; }}
.ox-flow .d {{ font-size: 0.83rem; color: {CHARCOAL}; line-height: 1.45; }}

.ox-insights {{ margin: 0.4rem 0 1rem; }}
.ox-insight {{ display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: 0.4rem 1.75rem;
  padding: 0.85rem 0; border-top: 1px solid var(--ox-border); }}
.ox-insight:last-child {{ border-bottom: 1px solid var(--ox-border); }}
.ox-insight h4 {{ margin: 0 0 0.2rem; font-size: 1.02rem; color: var(--ox-navy); line-height: 1.35; }}
.ox-insight .plain {{ margin: 0; font-size: 0.93rem; line-height: 1.55; }}
.ox-insight dl {{ display: grid; grid-template-columns: max-content 1fr; gap: 0.25rem 0.75rem; margin: 0;
  font-size: 0.84rem; }}
.ox-insight dt {{ color: var(--ox-muted); font-weight: 600; }}
.ox-insight dd {{ margin: 0; overflow-wrap: anywhere; }}
.ox-insight dd.avoid {{ color: var(--ox-coral-text); }}

.ox-metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1.25rem;
  margin: 0.5rem 0 1rem; }}
.ox-metric {{ border-top: 2px solid var(--ox-navy); padding-top: 0.45rem; }}
.ox-metric .l {{ font-size: 0.86rem; font-weight: 700; color: {CHARCOAL}; }}
.ox-metric .v {{ font-size: 1.55rem; font-weight: 700; color: var(--ox-navy); line-height: 1.2;
  font-variant-numeric: tabular-nums; margin: 0.1rem 0; overflow-wrap: anywhere; }}
.ox-metric .p {{ font-size: 0.84rem; line-height: 1.45; }}
.ox-metric .tech {{ font-size: 0.76rem; color: var(--ox-muted); margin-top: 0.2rem; }}

.ox-explain {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.4rem 1.5rem;
  margin: 0.2rem 0 0.9rem; font-size: 0.88rem; line-height: 1.5; }}
.ox-explain b {{ display: block; font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--ox-coral-text); margin-bottom: 0.1rem; }}
.ox-term {{ color: var(--ox-muted); font-size: 0.85em; overflow-wrap: anywhere; }}
.ox-chart-title {{ margin: 1rem 0 0; font-weight: 700; color: var(--ox-navy); font-size: 1rem; }}
.ox-chart-sub {{ margin: 0.1rem 0 0.4rem; font-size: 0.86rem; color: var(--ox-muted); }}

.ox-legend {{ margin: 0; padding: 0; list-style: none; }}
.ox-legend li {{ margin: 0 0 0.55rem; font-size: 0.82rem; line-height: 1.35; color: {CHARCOAL}; }}
.ox-legend li .ox-badge {{ margin-bottom: 0.15rem; }}
.ox-legend li span.m {{ display: block; color: var(--ox-muted); }}

.ox-badge.verified {{ color: {WHITE}; border-color: var(--ox-navy); background: var(--ox-navy); }}
.ox-badge.limited {{ color: var(--ox-navy); border-color: var(--ox-navy); background: {WHITE}; }}
.ox-badge.not-independent {{ color: var(--ox-coral-text); border-color: var(--ox-coral); border-style: dashed;
  background: {WHITE}; }}

@media (max-width: 900px) {{
  .ox-defs td:first-child {{ white-space: normal; }}
  .ox-insight {{ grid-template-columns: 1fr; }}
  .ox-flow .step {{ flex: 0 0 auto; min-width: 0; padding-bottom: 1.2rem; }}
  .ox-defs {{ min-width: 34rem; }}
  .ox-defs-wrap {{ background: linear-gradient(to left, rgba(0,0,0,.06), transparent 12px) right / 12px 100% no-repeat, {WHITE};
    background-attachment: scroll; }}
  .ox-kv dt {{ font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; margin-top: .35rem; }}
  .ox-kv dd {{ margin: 0 0 .15rem; }}
  .ox-badge {{ font-size: .76rem; }}
  button[role="tab"] {{ padding-left: .5rem; padding-right: .5rem; }}
  [data-testid="stMainBlockContainer"] {{ padding-left: 1rem; padding-right: 1rem; }}
}}
@media (max-width: 640px) {{
  .ox-title, .ox-hero .ox-title {{ font-size: 1.6rem; }}
  .ox-flow {{ flex-direction: column; }}
  .ox-flow .step {{ border-left: 1px solid var(--ox-border); border-top: 0; border-radius: 0; padding-right: 0.9rem; }}
  .ox-flow .step:first-child {{ border-top: 1px solid var(--ox-border); border-radius: 4px 4px 0 0; }}
  .ox-flow .step:last-child {{ border-radius: 0 0 4px 4px; }}
  .ox-flow .step:not(:last-child)::after {{ content: "↓"; right: 0.7rem; top: auto; bottom: 0.3rem; }}
  .ox-insight {{ grid-template-columns: 1fr; }}
  .ox-flow .step {{ flex: 0 0 auto; min-width: 0; padding-bottom: 1.2rem; }}
  .ox-defs {{ min-width: 34rem; }}
  .ox-defs-wrap {{ background: linear-gradient(to left, rgba(0,0,0,.06), transparent 12px) right / 12px 100% no-repeat, {WHITE};
    background-attachment: scroll; }}
  .ox-kv dt {{ font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; margin-top: .35rem; }}
  .ox-kv dd {{ margin: 0 0 .15rem; }}
  .ox-badge {{ font-size: .76rem; }}
  button[role="tab"] {{ padding-left: .5rem; padding-right: .5rem; }}
  .ox-kv {{ grid-template-columns: 1fr; }}
  .ox-kv dd {{ margin-bottom: 0.3rem; }}
  .ox-stat .v {{ font-size: 1.35rem; }}
}}
</style>
"""

BADGE_KINDS = {
    "evaluated", "exploratory", "unavailable", "not-run", "critical", "neutral",
    "verified", "limited", "not-independent",
}

# Which badge a registry status gets. Statuses not listed fall back to "neutral", so an
# unknown or unrun state is never given an evidence-bearing look.
STATUS_KIND = {
    "internally_evaluated": "exploratory",
    "externally_validated": "evaluated",
    "validated": "evaluated",
    "implemented": "neutral",
    "metadata_audited": "neutral",
    "planned": "unavailable",
    "blocked": "unavailable",
    "deferred": "unavailable",
    "dropped": "unavailable",
    "not_run": "not-run",
    "not_applicable": "unavailable",
    "passed": "evaluated",
    "warning": "exploratory",
    "failed": "critical",
}


# Evidence vocabulary shown to visitors. Each label carries its own meaning in words, so
# status never depends on colour alone. Assign a label only where project evidence supports it.
EVIDENCE = {
    "verified": ("Verified", "verified",
                 "A check was run and its saved evidence confirms it."),
    "limited": ("Limited evidence", "limited",
                "Tested on held-out or independent data, but with small groups or design caveats."),
    "exploratory": ("Exploratory", "exploratory",
                    "Internal result only. Known confounding may explain part of it."),
    "not-independent": ("Not independently validated", "not-independent",
                        "No separate, independent group of samples has confirmed it."),
    "blocked": ("Blocked", "unavailable",
                "Data exist, but something essential (such as outcome labels) is missing."),
    "not-implemented": ("Not implemented", "not-run",
                        "Planned or placeholder only. No analysis exists."),
}


def evidence(key: str) -> str:
    """Badge markup for one evidence label from EVIDENCE."""
    label, kind, _ = EVIDENCE[key]
    return badge(label, kind)


def evidence_legend(keys: Iterable[str] | None = None) -> None:
    rows = "".join(
        f"<li>{evidence(k)}<span class='m'>{escape(EVIDENCE[k][2])}</span></li>"
        for k in (keys or EVIDENCE)
    )
    html(f'<ul class="ox-legend">{rows}</ul>')


def term(plain: str, technical: str) -> str:
    """Plain wording first, the formal term kept beside it. Returns escaped markup."""
    return f'{escape(plain)} <span class="ox-term">({escape(technical)})</span>'


def status_label(value: object) -> str:
    return str(value).replace("_", " ").replace("-", " ").capitalize()


def badge(label: str, kind: str = "neutral") -> str:
    kind = kind if kind in BADGE_KINDS else "neutral"
    return f'<span class="ox-badge {kind}">{escape(str(label))}</span>'


def status_badge(status: object) -> str:
    return badge(status_label(status), STATUS_KIND.get(str(status), "neutral"))


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def inject_theme() -> None:
    html(CSS)


def divider() -> None:
    html('<hr class="ox-rule">')


def page_header(title: str, lede: str = "", eyebrow: str = "") -> None:
    parts = []
    if eyebrow:
        parts.append(f'<p class="ox-eyebrow">{escape(eyebrow)}</p>')
    parts.append(f'<h1 class="ox-title">{escape(title)}</h1>')
    if lede:
        parts.append(f'<p class="ox-lede">{escape(lede)}</p>')
    html("".join(parts))


NOTICE_KINDS = {"critical": "", "caution": " caution", "info": " info"}


def notice(message: str, lead: str = "Research prototype.", kind: str = "critical") -> None:
    """Left-ruled notice. `critical` (deep red) is reserved for the non-diagnostic disclaimer;
    `caution` (coral) marks documented limitations; `info` (navy) marks reading notes."""
    css = NOTICE_KINDS.get(kind, "")
    html(f'<div class="ox-notice{css}" role="note"><b>{escape(lead)}</b> {escape(message)}</div>')


def hero(title: str, lede: str, eyebrow: str = "", meta: str = "") -> None:
    """Landing header. `meta` may contain trusted markup from `badge`."""
    eyebrow_html = f'<p class="ox-eyebrow">{escape(eyebrow)}</p>' if eyebrow else ""
    meta_html = f'<div class="ox-meta">{meta}</div>' if meta else ""
    html(
        f'<div class="ox-hero">{eyebrow_html}<h1 class="ox-title">{escape(title)}</h1>'
        f'<p class="ox-lede">{escape(lede)}</p>{meta_html}</div>'
    )


def empty_state(title: str, detail: str = "") -> None:
    """A missing or unavailable result. Dashed, neutral: never styled like a result."""
    extra = f" {escape(detail)}" if detail else ""
    html(f'<div class="ox-empty" role="status"><b>{escape(title)}</b>{extra}</div>')


def dataset_card(name: str, status_markup: str, facts: Iterable[tuple[str, str]], note: str = "") -> None:
    """Dataset summary. `status_markup` is trusted markup from `badge`; facts are escaped text."""
    rows = "".join(f"<dt>{escape(k)}</dt><dd>{escape(str(v))}</dd>" for k, v in facts)
    note_html = f'<p class="ox-note">{escape(note)}</p>' if note else ""
    html(
        f'<div class="ox-card"><div class="ox-card-head"><b>{escape(name)}</b>{status_markup}</div>'
        f'<dl class="ox-kv">{rows}</dl>{note_html}</div>'
    )


def key_values(rows: Iterable[tuple[str, str]], code: bool = False) -> None:
    """Compact provenance list. Values are escaped; `code` renders them monospaced."""
    fmt = (lambda v: f"<code>{escape(v)}</code>") if code else escape
    body = "".join(f"<dt>{escape(k)}</dt><dd>{fmt(str(v))}</dd>" for k, v in rows)
    html(f'<div class="ox-card"><dl class="ox-kv" style="margin:0">{body}</dl></div>')


def research_flow(steps: Iterable[tuple[str, str, str]]) -> None:
    """Left-to-right research workflow: (step kicker, title, description). Stacks on narrow screens."""
    cells = "".join(
        f'<div class="step"><div class="k">{escape(k)}</div><div class="t">{escape(t)}</div>'
        f'<div class="d">{escape(d)}</div></div>'
        for k, t, d in steps
    )
    html(f'<div class="ox-flow" role="list">{cells}</div>')


def insights(rows: Iterable[dict]) -> None:
    """Findings as ruled rows. Keys: title, plain, level (EVIDENCE key), dataset, avoid.
    Text is escaped; nothing here computes or ranks a result."""
    items = []
    for r in rows:
        items.append(
            '<div class="ox-insight">'
            f'<div><h4>{escape(r["title"])}</h4><p class="plain">{escape(r["plain"])}</p></div>'
            f'<dl><dt>Evidence</dt><dd>{evidence(r["level"])}</dd>'
            f'<dt>Data</dt><dd>{escape(r["dataset"])}</dd>'
            f'<dt>Do not conclude</dt><dd class="avoid">{escape(r["avoid"])}</dd></dl></div>'
        )
    html(f'<div class="ox-insights">{"".join(items)}</div>')


def metric_explainers(items: Iterable[tuple[str, str, str, str]]) -> None:
    """(plain label, value, plain meaning, technical name). Values are passed in already formatted."""
    cells = "".join(
        f'<div class="ox-metric"><div class="l">{escape(label)}</div><div class="v">{escape(value)}</div>'
        f'<div class="p">{escape(meaning)}</div><div class="tech">Technical: {escape(tech)}</div></div>'
        for label, value, meaning, tech in items
    )
    html(f'<div class="ox-metrics">{cells}</div>')


def what_why(looking: str, means: str, matters: str) -> None:
    """The three questions every result should answer, in that order."""
    html(
        '<div class="ox-explain">'
        f"<div><b>What you are looking at</b>{escape(looking)}</div>"
        f"<div><b>What it means</b>{escape(means)}</div>"
        f"<div><b>Why it matters</b>{escape(matters)}</div></div>"
    )


def chart_heading(title: str, subtitle: str = "") -> None:
    sub = f'<p class="ox-chart-sub">{escape(subtitle)}</p>' if subtitle else ""
    html(f'<p class="ox-chart-title">{escape(title)}</p>{sub}')


def explainer(title: str, markdown: str) -> None:
    """Expandable scientific explanation."""
    with st.expander(title):
        st.markdown(markdown)


def section(title: str, description: str = "") -> None:
    desc = f"<p>{escape(description)}</p>" if description else ""
    html(f'<div class="ox-section"><h3>{escape(title)}</h3>{desc}</div>')


def stat_row(stats: Iterable[tuple[str, str, str]]) -> None:
    """Ruled figures: (label, value, optional note). Plain text only, escaped."""
    cells = "".join(
        f'<div class="ox-stat"><div class="l">{escape(label)}</div>'
        f'<div class="v">{escape(value)}</div>'
        + (f'<div class="n">{escape(note)}</div>' if note else "")
        + "</div>"
        for label, value, note in stats
    )
    html(f'<div class="ox-stats">{cells}</div>')


def group_card(kind: str, badge_label: str, title: str, blurb: str, items: Iterable[str]) -> str:
    """HTML for one evidence group. `items` may contain trusted markup from `badge`."""
    rows = "".join(f"<li>{item}</li>" for item in items) or "<li>None recorded.</li>"
    css = {"evaluated": "", "exploratory": " exploratory"}.get(kind, " unavailable")
    return (
        f'<div class="ox-group{css}">{badge(badge_label, kind)}'
        f"<h4>{escape(title)}</h4><p>{escape(blurb)}</p><ul>{rows}</ul></div>"
    )


def definitions(rows: Iterable[tuple[str, str]], head: tuple[str, str]) -> None:
    body = "".join(
        f"<tr><td>{escape(term)}</td><td>{escape(text)}</td></tr>" for term, text in rows
    )
    html(
        '<div class="ox-defs-wrap"><table class="ox-defs">'
        f"<thead><tr><th>{escape(head[0])}</th><th>{escape(head[1])}</th></tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def evidence_table(rows: Iterable[tuple[str, str, str]], head: tuple[str, str, str]) -> None:
    """Three-column table: label, status badge markup (trusted), explanation (escaped)."""
    body = "".join(
        f"<tr><td>{escape(label)}</td><td>{badge_markup}</td>"
        f"<td style='font-weight:400;white-space:normal'>{escape(text)}</td></tr>"
        for label, badge_markup, text in rows
    )
    html(
        '<div class="ox-defs-wrap"><table class="ox-defs">'
        f"<thead><tr><th>{escape(head[0])}</th><th>{escape(head[1])}</th><th>{escape(head[2])}</th></tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def show_table(df, labels: dict[str, str] | None = None, **kwargs) -> None:
    """Scientific table: no index, full width, optional display-only column labels."""
    config = {
        col: st.column_config.Column(label) for col, label in (labels or {}).items() if col in df
    }
    st.dataframe(df, hide_index=True, width="stretch", column_config=config or None, **kwargs)


# Charts --------------------------------------------------------------------

def apply_plot_theme() -> None:
    """White plotting surfaces, charcoal text, quiet axes. Call once per run."""
    import seaborn as sns

    sns.set_theme(
        style="ticks",
        rc={
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": CHARCOAL,
            "axes.titlecolor": NAVY,
            "axes.titleweight": "bold",
            "text.color": CHARCOAL,
            "xtick.color": CHARCOAL,
            "ytick.color": CHARCOAL,
            "grid.color": BORDER,
            "legend.frameon": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "figure.dpi": 110,
            "figure.autolayout": True,
            "axes.prop_cycle": cycler(color=[NAVY, CORAL, MUTED, PERIWINKLE]),
        },
    )
