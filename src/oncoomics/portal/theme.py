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

.ox-side-brand {{ font-size: 1.25rem; font-weight: 700; color: var(--ox-navy);
  letter-spacing: -0.01em; margin: 0; }}
.ox-side-sub {{ font-size: 0.82rem; color: var(--ox-muted); margin: 0.1rem 0 0.9rem; }}
.ox-side-h {{ font-size: 0.72rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--ox-muted); margin: 1.1rem 0 0.4rem; }}
.ox-side-row {{ font-size: 0.85rem; margin: 0.3rem 0; line-height: 1.4; }}

@media (max-width: 640px) {{
  .ox-title {{ font-size: 1.7rem; }}
  .ox-stat .v {{ font-size: 1.35rem; }}
}}
</style>
"""

BADGE_KINDS = {"evaluated", "exploratory", "unavailable", "not-run", "critical", "neutral"}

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
}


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


def notice(message: str, lead: str = "Research prototype.") -> None:
    html(f'<div class="ox-notice" role="note"><b>{escape(lead)}</b> {escape(message)}</div>')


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
            "axes.prop_cycle": cycler(color=[NAVY, CORAL, MUTED, PERIWINKLE]),
        },
    )
