"""Shared look for the dashboard pages."""
import streamlit as st


def apply_theme() -> None:
    """Add the project's styles to the current page."""
    st.markdown(
        """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #17283f;
        --muted: #718198;
        --line: #e7edf3;
        --surface: #ffffff;
        --canvas: #f5f7fa;
        --teal: #178f83;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--canvas); }
    [data-testid="stHeader"] { background: rgba(245,247,250,.92); }
    [data-testid="stSidebar"] {
        background: #fff;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: var(--ink) !important; }
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div {
        background: #fff !important;
        color: var(--ink) !important;
        border-color: #d7e0e9 !important;
    }
    [data-baseweb="select"] input,
    [data-baseweb="input"] input { color: var(--ink) !important; }
    [data-baseweb="tag"] {
        background: #e6f4f1 !important;
        color: #167b71 !important;
    }
    [data-baseweb="tag"] span { color: #167b71 !important; }
    [data-testid="stWidgetLabel"] p { color: var(--muted) !important; }
    [data-testid="stSlider"] [role="slider"] { background: var(--teal) !important; }
    .block-container { max-width: 1440px; padding-top: 4rem; padding-bottom: 3rem; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif; color: var(--ink); letter-spacing: -.035em; }
    h1 { font-size: 2.15rem !important; font-weight: 800 !important; margin-bottom: .15rem !important; }
    h1 [data-testid="stHeaderActionElements"] { display: none !important; }
    h2 { font-size: 1.25rem !important; font-weight: 700 !important; }
    h3 { font-size: 1.03rem !important; font-weight: 700 !important; }
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 3px 12px rgba(30,55,80,.035);
    }
    [data-testid="stMetricLabel"] p { color: var(--muted); font-size: .82rem; font-weight: 600; }
    [data-testid="stMetricValue"] { color: var(--ink); font-family: 'Manrope', sans-serif; font-weight: 800; font-size: 1.65rem; }
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 4px;
    }
    [data-testid="stPlotlyChart"] {
        padding: 0;
        overflow: hidden;
    }
    .eyebrow {
        display: inline-flex; align-items: center;
        color: #0f625c !important; background: #e7f2f0; border: 1px solid #c7dfdb;
        border-radius: 999px; padding: .28rem .65rem;
        font-family: 'Manrope', sans-serif; font-weight: 800;
        font-size: .76rem; line-height: 1.4;
        text-transform: uppercase; letter-spacing: .1em; margin-bottom: .65rem;
    }
    .subtitle { color: var(--muted); font-size: .98rem; margin-bottom: 1.45rem; }
    [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
    .section-label {
        color: var(--muted); text-transform: uppercase; letter-spacing: .1em;
        font-size: .72rem; font-weight: 700; margin: .25rem 0 .55rem;
    }
    .chart-legend {
        display: flex; flex-wrap: wrap; gap: .45rem 1.15rem;
        align-items: center; margin: .1rem 0 .45rem; color: var(--muted);
        font-size: .86rem; font-weight: 600;
    }
    .chart-legend-item { display: inline-flex; align-items: center; gap: .42rem; }
    .chart-legend-dot { width: .72rem; height: .72rem; border-radius: 50%; display: inline-block; }
    .insight-card {
        background: #fff; border: 1px solid var(--line); border-left: 4px solid var(--teal);
        border-radius: 12px; padding: 16px 18px; min-height: 100px;
    }
    .insight-title { color: var(--muted); font-size: .78rem; font-weight: 600; margin-bottom: 5px; }
    .insight-value { color: var(--ink); font-family: 'Manrope',sans-serif; font-size: 1.15rem; font-weight: 800; }
    .insight-note { color: var(--muted); font-size: .78rem; margin-top: 3px; }
    .brand-mark {
        font-family: 'Manrope',sans-serif; color: var(--ink); font-weight: 800;
        font-size: 1.03rem; padding: .2rem 0 1.1rem;
    }
    .brand-dot { color: var(--teal); }
    div[data-testid="stRadio"] > div { gap: .45rem; }
    div[data-testid="stRadio"] label {
        border: 1px solid var(--line); border-radius: 9px; padding: .35rem .7rem;
        background: #fff;
    }
    div[data-testid="stRadio"] label,
    div[data-testid="stRadio"] label p { color: var(--ink) !important; }
    div[data-testid="stRadio"] [role="radio"][aria-checked="true"] {
        background-color: var(--teal) !important;
        border-color: var(--teal) !important;
    }
    @media (max-width: 800px) {
        .block-container { padding: 4rem 1rem 2rem; }
        h1 { font-size: 1.7rem !important; }
    }
    </style>
    """,
        unsafe_allow_html=True,
    )


def style_chart(fig, height: int = 360):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=52, b=48),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#64748b", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.16,
            xanchor="left",
            x=0,
            title_text="",
            font=dict(color="#64748b"),
        ),
        title=dict(
            text=fig.layout.title.text,
            font=dict(family="Manrope, sans-serif", color="#17283f", size=15),
            x=0.02,
            xanchor="left",
            y=0.98,
            yanchor="top",
            automargin=True,
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#e7edf3",
        zeroline=False,
        tickfont=dict(color="#64748b"),
        title_font=dict(color="#64748b"),
        tickangle=0,
    )
    fig.update_yaxes(
        gridcolor="#edf1f5",
        zeroline=False,
        tickfont=dict(color="#64748b"),
        title_font=dict(color="#64748b"),
    )
    return fig


def insight_card(title: str, value: str, note: str) -> str:
    return (
        '<div class="insight-card">'
        f'<div class="insight-title">{title}</div>'
        f'<div class="insight-value">{value}</div>'
        f'<div class="insight-note">{note}</div>'
        "</div>"
    )
