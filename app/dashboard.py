"""Grahak Gyaan dashboard. Run from the project root: streamlit run app/dashboard.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import CAMPAIGNS, CHANNELS, CONTROL, FEATURES, METRICS_PATH, ZIP_CODES, load_campaign_data
from src.messages import write_message
from src.policy import DEFAULT_COST, DEFAULT_MARGIN, recommend
from src.predict import load_engine

INK, MUTED, GRID = "#17283f", "#52637a", "#e7edf3"
NAMES = {"Mens E-Mail": "Men's e-mail", "Womens E-Mail": "Women's e-mail", CONTROL: "No e-mail"}
COLORS = {"Mens E-Mail": "#2a78d6", "Womens E-Mail": "#c2571a", CONTROL: "#8a94a3"}
PLOT = {"displayModeBar": False}

st.set_page_config(page_title="Grahak Gyaan", page_icon="◈", layout="wide")
st.markdown(
    """<style>
    .block-container { max-width: 1200px; padding-top: 3.5rem; }
    [data-testid="stMetric"] { background: #fff; border: 1px solid #e7edf3; border-radius: 12px; padding: 14px 16px; }
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_engine():
    return load_engine()


@st.cache_data
def get_metrics():
    return json.loads(METRICS_PATH.read_text())


@st.cache_data
def get_sample():
    data = load_campaign_data().sample(5000, random_state=42)
    return get_engine().uplift(data)


def style(fig, x_title, y_title, height=360, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=10, r=20, t=40, b=10), showlegend=legend,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=13), legend=dict(orientation="h", y=1.12, x=0),
    )
    fig.update_xaxes(title=x_title, gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def points(value):
    return f"{value * 100:+.1f} pts"


try:
    engine, metrics = get_engine(), get_metrics()
except FileNotFoundError as error:
    st.error(f"{error}")
    st.stop()

with st.sidebar:
    st.header("Grahak Gyaan")
    st.caption("Business assumptions. These are your inputs, not values measured in the data.")
    margin = st.slider("Profit margin (%)", 5, 80, int(DEFAULT_MARGIN * 100), 5) / 100
    cost = st.number_input("Cost per customer contacted ($)", 0.0, 5.0, DEFAULT_COST, 0.01)
    st.caption(f"Average spend per visit in the training data: ${engine.value_per_visit:.2f}")

st.title("Who should get which campaign?")
st.write("Predicts how much an e-mail changes each customer's chance of visiting, then checks if it is worth the cost.")
page = st.segmented_control(
    "View", ["Campaign results", "One customer", "Score a file", "Profit simulator", "Model evidence"],
    default="Campaign results", required=True, label_visibility="collapsed")

if page == "Campaign results":
    st.subheader("Both e-mails brought in extra visits")
    results = pd.DataFrame(metrics["campaign_results"])
    visits = results[results["outcome"] == "visit"].set_index("campaign")
    spend = results[results["outcome"] == "spend"].set_index("campaign")
    cards = st.columns(4)
    cards[0].metric("Customers in the test", f"{metrics['rows']:,}")
    cards[1].metric("Visit rate, no e-mail", f"{visits['control_mean'].iloc[0]:.1%}")
    cards[2].metric("Men's e-mail effect", points(visits.loc["Mens E-Mail", "lift"]))
    cards[3].metric("Women's e-mail effect", points(visits.loc["Womens E-Mail", "lift"]))
    fig = go.Figure()
    for arm in CAMPAIGNS:
        row = visits.loc[arm]
        fig.add_bar(x=[row["lift"] * 100], y=[NAMES[arm]], orientation="h", marker_color=COLORS[arm], width=0.45,
                    error_x=dict(type="data", symmetric=False, array=[(row["high"] - row["lift"]) * 100],
                                 arrayminus=[(row["lift"] - row["low"]) * 100], color=INK, thickness=1.5),
                    hovertemplate="%{y}: +%{x:.1f} points<extra></extra>")
    st.plotly_chart(style(fig, "Extra visits (percentage points, with 95% interval)", None, 230, False), config=PLOT)
    st.caption("Customers were assigned to groups at random, so these differences can be read as caused by the e-mail.")
    table = pd.DataFrame({
        "Campaign": [NAMES[a] for a in CAMPAIGNS],
        "Visit rate": [f"{visits.loc[a, 'group_mean']:.1%}" for a in CAMPAIGNS],
        "Extra visits": [points(visits.loc[a, "lift"]) for a in CAMPAIGNS],
        "Extra spend per customer": [f"${spend.loc[a, 'lift']:.2f}" for a in CAMPAIGNS],
    })
    st.dataframe(table, hide_index=True)

elif page == "One customer":
    form, answer = st.columns([1, 1.3], gap="large")
    with form:
        st.subheader("Customer details")
        customer = pd.DataFrame([{
            "recency": st.slider("Months since last purchase", 1, 12, 6),
            "history": st.number_input("Spend in the past year ($)", 0.0, 5000.0, 240.0, 10.0),
            "mens": int(st.checkbox("Bought men's products", True)),
            "womens": int(st.checkbox("Bought women's products")),
            "newbie": int(st.checkbox("New customer (past 12 months)")),
            "zip_code": st.selectbox("Area type", ZIP_CODES, 1),
            "channel": st.selectbox("Purchase channel", CHANNELS, 2),
        }])
    result = engine.score(customer, margin, cost).iloc[0]
    campaign = result["recommended_campaign"]
    with answer:
        st.subheader(f"Recommendation: {NAMES[campaign]}")
        cards = st.columns(3)
        cards[0].metric("Men's (points)", f"{result['mens_uplift'] * 100:+.1f}")
        cards[1].metric("Women's (points)", f"{result['womens_uplift'] * 100:+.1f}")
        cards[2].metric("Expected profit", f"${result['expected_profit']:.3f}")
        st.write(f"Customer segment: **{result['customer_segment']}**")
        st.caption("Points are the predicted change in the chance of a visit. In the held-out test, these "
                   "recommendations did not beat sending the men's e-mail to everyone. See Model evidence.")
        shown = campaign if campaign != CONTROL else "Mens E-Mail"
        effects, base = engine.explain(customer, shown)
        effect = effects.iloc[0].sort_values(key=abs) * 100
        fig = go.Figure(go.Bar(
            x=effect, y=effect.index, orientation="h", width=0.6,
            marker_color=np.where(effect >= 0, "#2a78d6", "#d1495b"),
            hovertemplate="%{y}: %{x:+.2f} points<extra></extra>"))
        st.markdown(f"**What moves the {NAMES[shown].lower()} uplift** (average: {points(base)})")
        st.plotly_chart(style(fig, "Change in uplift (percentage points)", None, 320, False), config=PLOT)
        st.caption("Blue raises the predicted uplift and red lowers it. This explains the model, not the customer's motives.")
        if st.button("Write campaign message"):
            text, source = write_message(campaign, result["customer_segment"])
            st.text_area("Draft message", text, height=150)
            st.caption("Written from a template." if source == "template" else f"Written by {source}. Check before sending.")

elif page == "Score a file":
    st.subheader("Score a customer file")
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{c}`" for c in FEATURES) + ".")
    example = load_campaign_data().sample(50, random_state=1)[list(FEATURES)]
    st.download_button("Download an example file", example.to_csv(index=False), "example_customers.csv", "text/csv")
    upload = st.file_uploader("Customer CSV", type="csv")
    if upload is not None:
        try:
            scored = engine.score(pd.read_csv(upload), margin, cost)
        except (ValueError, UnicodeDecodeError) as error:
            st.error(str(error))
        else:
            counts = scored["recommended_campaign"].value_counts()
            cards = st.columns(4)
            cards[0].metric("Customers", f"{len(scored):,}")
            for card, arm in zip(cards[1:], (*CAMPAIGNS, CONTROL)):
                card.metric(NAMES[arm], f"{counts.get(arm, 0):,}")
            st.dataframe(scored, hide_index=True)
            st.download_button("Download results", scored.to_csv(index=False), "campaign_plan.csv", "text/csv", type="primary")

elif page == "Profit simulator":
    st.subheader("How campaign cost changes the plan")
    uplift = get_sample()
    plan = recommend(uplift, engine.value_per_visit, margin, cost)
    shares = plan["recommended_campaign"].value_counts(normalize=True)
    cards = st.columns(4)
    cards[0].metric("Predicted profit per 1,000", f"${plan['expected_profit'].mean() * 1000:,.0f}")
    for card, arm in zip(cards[1:], (*CAMPAIGNS, CONTROL)):
        card.metric(f"{NAMES[arm]} share", f"{shares.get(arm, 0):.0%}")
    costs = np.linspace(0, max(0.4, cost * 1.5), 41)
    mix = [recommend(uplift, engine.value_per_visit, margin, c)["recommended_campaign"].value_counts(normalize=True) for c in costs]
    fig = go.Figure()
    for arm in (*CAMPAIGNS, CONTROL):
        fig.add_scatter(x=costs, y=[m.get(arm, 0) * 100 for m in mix], name=NAMES[arm], mode="lines",
                        line=dict(color=COLORS[arm], width=2), hovertemplate="%{y:.0f}%")
    fig.add_vline(x=cost, line=dict(color=MUTED, dash="dot", width=1))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(tickprefix="$", tickformat=".2f")
    fig.update_yaxes(ticksuffix="%", range=[0, 102])
    st.plotly_chart(style(fig, "Cost per customer contacted", "Share of customers"), config=PLOT)
    st.caption("Model predictions for 5,000 sampled customers. The dotted line is your current cost. "
               "See Model evidence for results measured on held-out customers.")

else:
    policies = pd.DataFrame(metrics["policies"]).set_index("policy")
    gap = policies.loc["Decision engine"]
    low, high = gap["profit_vs_mens_interval"]
    st.subheader("What the held-out test shows")
    st.warning(
        f"At a {metrics['assumptions']['margin']:.0%} margin and ${metrics['assumptions']['cost']:.2f} cost, the engine did not beat "
        f"sending the men's e-mail to everyone. Its profit was ${abs(gap['profit_vs_mens']):.0f} "
        f"{'lower' if gap['profit_vs_mens'] < 0 else 'higher'} per 1,000 customers "
        f"(95% interval: {low:+.0f} to {high:+.0f}). Use it to rank customers, and run an A/B test before relying on it.")
    st.dataframe(pd.DataFrame({
        "Policy": policies.index, "Contacted": [f"{v:.0%}" for v in policies["contacted"]],
        "Visit rate": [f"{v:.1%}" for v in policies["visit_rate"]],
        "Profit per 1,000": [f"${v:,.0f}" for v in policies["profit_per_1000"]],
        "95% interval": [f"${a:,.0f} to ${b:,.0f}" for a, b in policies["profit_interval"]],
    }), hide_index=True)
    arm = st.selectbox("Campaign", CAMPAIGNS, 1, format_func=NAMES.get)
    result = metrics["uplift_test"][arm]
    fig = go.Figure()
    end = result["uplift"]["gain"][-1]
    fig.add_scatter(x=[0, 100], y=[0, end], name="Random targeting", mode="lines", line=dict(color=COLORS[CONTROL], width=2, dash="dash"))
    for key, name, color in (("response", "Response model", "#c2571a"), ("uplift", "Uplift model", "#2a78d6")):
        fig.add_scatter(x=np.array(result[key]["share"]) * 100, y=result[key]["gain"], name=name, mode="lines",
                        line=dict(color=color, width=2), hovertemplate="%{y:.1f}")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(ticksuffix="%")
    st.markdown("**Qini curve: extra visits as more customers are contacted**")
    st.plotly_chart(style(fig, "Customers contacted, best first", "Extra visits per 1,000 contacted at full reach"), config=PLOT)
    a, b = result["uplift"]["captured_interval"]
    q_low, q_high = result["uplift"]["interval"]
    verdict = "better than random" if q_low > 0 else "not clearly better than random"
    st.write(f"Contacting the top half captured **{result['uplift']['captured_at_half']:.0%}** of the extra visits "
             f"(95% interval: {a:.0%} to {b:.0%}). The uplift ranking is **{verdict}** "
             f"(Qini {result['uplift']['qini']:.1f}, interval {q_low:.1f} to {q_high:.1f}).")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**What matters most to the model (SHAP)**")
        weights = pd.Series(metrics["shap_importance"][arm]).sort_values() * 100
        fig = go.Figure(go.Bar(x=weights, y=weights.index, orientation="h", marker_color="#2a78d6", width=0.6,
                               hovertemplate="%{y}: %{x:.2f} points<extra></extra>"))
        st.plotly_chart(style(fig, "Average effect on uplift (points)", None, 320, False), config=PLOT)
    with right:
        st.markdown("**Customer segments (training data)**")
        st.caption("Months since last purchase (average) and past-year spend (median).")
        profile = pd.DataFrame(metrics["segment_profile"])
        st.dataframe(pd.DataFrame({
            "Segment": profile["name"], "Customers": profile["customers"],
            "Months": profile["recency"].round(1), "Spend": profile["history"].map("${:,.0f}".format),
        }), hide_index=True)
