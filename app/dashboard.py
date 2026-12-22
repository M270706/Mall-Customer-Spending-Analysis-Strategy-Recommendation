import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import allocation, coupons
from app.theme import apply_theme, insight_card, style_chart

TEAL, AMBER, GREY = "#178f83", "#e6a84b", "#8fa3bf"
CHART = {"width": "stretch", "config": {"displayModeBar": False}}

st.set_page_config(page_title="CouponCompass", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
apply_theme()


@st.cache_data(show_spinner="Training and testing the coupon model...")
def load_results() -> dict:
    results = coupons.evaluate_on_test(coupons.load_mailings())
    choices = allocation.load_choices()
    return {**results, "choices": choices, "chances": allocation.predict_chances(results["model"], choices)}


try:
    results = load_results()
except (FileNotFoundError, KeyError, ValueError) as error:
    st.error(f"Unable to load the coupon data: {error}")
    st.stop()
choices, chances = results["choices"], results["chances"]

with st.sidebar:
    st.markdown('<div class="brand-mark">COUPON<span class="brand-dot">COMPASS</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Coupon slots</div>', unsafe_allow_html=True)
    slots = [st.slider(f"Campaign {name}", 0, 400, 100, 10, key=f"slots_{name}") for name in allocation.CAMPAIGNS]
    st.markdown('<div class="section-label">Costs and profit</div>', unsafe_allow_html=True)
    extra_profit = st.number_input("Extra profit per redeeming household ($)", 0.0, 200.0, allocation.EXTRA_PROFIT, 1.0, key="extra_profit",
                                   help="An assumption: profit that would not have happened without the coupon, before the coupon's cost.")
    coupon_cost = st.number_input("Coupon cost per redeeming household ($)", 0.0, 50.0, allocation.COUPON_COST, 0.25, key="coupon_cost",
                                  help="A rough estimate from the data: about 2.7 coupons at an average of $1.41.")
    mailing_cost = st.number_input("Cost per mailing ($)", 0.0, 20.0, allocation.MAILING_COST, 0.10, key="mailing_cost",
                                   help="An assumption: the data has no mailing costs.")
    st.divider()
    st.caption("Data: The Complete Journey, 84.51°")

st.markdown('<div class="eyebrow">CouponCompass · Real household shopping</div>', unsafe_allow_html=True)
st.title("Who should get which coupon?")
st.markdown(
    '<div class="subtitle">First predict who will use each coupon, then work out the best way to share a limited number.</div>',
    unsafe_allow_html=True,
)
page = st.radio("Choose a view", ["The plan", "The prediction"], horizontal=True, label_visibility="collapsed")

if page == "The plan":
    st.subheader("The best way to share the coupons")
    st.caption(
        f"{len(chances):,} households and three campaigns, planned on 4 October 2017. Each household gets at most one campaign. "
        "Change the slots, costs and profit on the left."
    )
    values = allocation.expected_values(chances, extra_profit, coupon_cost, mailing_cost)
    plan = allocation.best_plan(values, slots)
    greedy = allocation.greedy_plan(values, slots)
    used = plan["chosen"].sum(axis=0)

    if not used.sum():
        st.warning("With these numbers, no mailing is expected to pay for itself, so the best plan is to send nothing.")

    cards = st.columns(3)
    cards[0].metric("Predicted value of the plan", f"${plan['value']:,.0f}")
    cards[1].metric("Better than the simple rule by", f"${plan['value'] - greedy['value']:,.0f}",
                    help="The simple rule keeps taking the best single match that is still free.")
    cards[2].metric("Coupons sent", f"{used.sum():,} of {sum(slots):,}", help="Slots stay empty when a mailing would cost more than it is expected to earn.")

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        rules = pd.DataFrame({
            "Method": ["Random households", "Simple rule", "Best plan"],
            "Value": [allocation.random_value(values, slots), greedy["value"], plan["value"]],
        })
        fig = px.bar(rules, x="Value", y="Method", color="Method", text_auto="$,.0f", title="Predicted value by method",
                     color_discrete_map={"Random households": GREY, "Simple rule": AMBER, "Best plan": TEAL},
                     category_orders={"Method": rules["Method"].tolist()}, labels={"Value": "Predicted value ($)", "Method": ""})
        fig = style_chart(fig, 320)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, **CHART)
    with right:
        st.markdown('<div class="section-label">What is one more slot worth?</div>', unsafe_allow_html=True)
        for name, price, sent, limit in zip(allocation.CAMPAIGNS, plan["shadow_prices"], used, slots):
            note = f"{sent} of {limit} slots used"
            st.markdown(insight_card(f"Campaign {name}", f"${price:.2f}", note), unsafe_allow_html=True)
            st.write("")
    st.caption("The value of one more slot is the shadow price. It is zero when a campaign already has more slots than it needs.")

    st.subheader("Would these picks have worked?")
    history = allocation.check_against_history(choices, chances, plan["chosen"])
    st.dataframe(history, width="stretch", hide_index=True, column_config={
        "Actual rate": st.column_config.NumberColumn("Really redeemed", format="percent"),
        "Predicted rate": st.column_config.NumberColumn("Model predicted", format="percent"),
    })
    st.caption(
        "Only pairs that the store really mailed can be checked. This shows that the picks were good, "
        "but not that the plan would beat the simple rule in real life."
    )

    st.subheader("The coupon list")
    picked = pd.DataFrame(plan["chosen"], index=chances.index, columns=chances.columns)
    listing = pd.DataFrame({
        "household_id": chances.index[picked.any(axis=1)],
        "campaign": picked.idxmax(axis=1)[picked.any(axis=1)].to_numpy(),
        "chance": chances.where(picked).max(axis=1)[picked.any(axis=1)].to_numpy(),
        "expected_value": values.where(picked).max(axis=1)[picked.any(axis=1)].to_numpy(),
    }).sort_values("expected_value", ascending=False)
    st.dataframe(listing, width="stretch", hide_index=True, height=320, column_config={
        "household_id": "Household", "campaign": st.column_config.NumberColumn("Campaign", format="%d"),
        "chance": st.column_config.NumberColumn("Predicted chance", format="percent"),
        "expected_value": st.column_config.NumberColumn("Expected value ($)", format="%.2f"),
    })
    st.download_button("Download the coupon list", listing.to_csv(index=False).encode("utf-8"), "coupon_plan.csv", "text/csv",
                       disabled=listing.empty, type="primary")

    with st.expander("Why not just give each coupon to the most likely household?"):
        st.markdown(
            "Imagine two households and two campaigns with one coupon each:\n\n"
            "| | Campaign 1 | Campaign 2 |\n|---|---:|---:|\n| Household A | $5 | $4 |\n| Household B | $4 | $1 |\n\n"
            "The simple rule gives Campaign 1 to A, because \\$5 is the biggest number. B is left with \\$1, so the total is **\\$6**.\n\n"
            "Looking at everyone together, A takes Campaign 2 and B takes Campaign 1. The total is **\\$8**."
        )

else:
    metrics, test = results["metrics"], results["mailings"]
    st.subheader("Can we trust the prediction?")
    st.caption(
        f"The model learned from campaigns that ended before October 2017, then scored {len(test):,} mailings from the four campaigns "
        "that ran between October and December."
    )
    model, baseline = metrics.loc[coupons.MODEL_NAME], metrics.loc[coupons.BEST_BASELINE]
    low, high = results["auc_range"]
    gain_low, gain_high = results["auc_gain_range"]
    cards = st.columns(3)
    cards[0].markdown(insight_card("Ranking quality (ROC AUC)", f"{model['ROC AUC']:.3f}", f"95% range {low:.3f} to {high:.3f}; 0.5 is random"), unsafe_allow_html=True)
    cards[1].markdown(insight_card("Best simple baseline: past redemptions", f"{baseline['ROC AUC']:.3f}", f"Model gain of {gain_low:.3f} to {gain_high:.3f} (95% range)"), unsafe_allow_html=True)
    cards[2].markdown(insight_card("Lift in the top 20%", f"{model['Lift in top 20%']:.2f}×", f"{test['redeemed'].mean():.1%} of all mailings were redeemed"), unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")
    with left:
        calibration = coupons.calibration_table(test)
        edge = float(calibration[["predicted", "actual"]].to_numpy().max()) * 1.08
        fig = go.Figure([
            go.Scatter(x=[0, edge], y=[0, edge], mode="lines", name="Perfect match", line=dict(dash="dot", color="#718198")),
            go.Scatter(x=calibration["predicted"], y=calibration["actual"], mode="lines+markers", name="Model", line_color=TEAL, marker_size=8),
        ])
        fig.update_layout(title="Predicted and actual redemption", xaxis_title="Predicted chance", yaxis_title="Mailings redeemed")
        fig = style_chart(fig, 400)
        fig.update_layout(legend_y=1.02, margin_t=80)
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, **CHART)
    with right:
        weights = results["weights"].sort_values().rename_axis("Detail").reset_index(name="Weight")
        weights["Effect"] = weights["Weight"].gt(0).map({True: "Raises the chance", False: "Lowers the chance"})
        fig = px.bar(weights, x="Weight", y="Detail", color="Effect", title="What moves the score",
                     color_discrete_map={"Raises the chance": TEAL, "Lowers the chance": AMBER},
                     category_orders={"Detail": weights["Detail"].tolist()[::-1]}, labels={"Detail": ""})
        fig = style_chart(fig, 400)
        fig.update_layout(legend_y=1.02, margin_t=80)
        st.plotly_chart(fig, **CHART)
    st.dataframe(metrics.round(3), width="stretch")
    st.caption(
        "Details that overlap, such as spend and trips, share their effect, so single weights are approximate and are not causes. "
        "The highest scores are too confident, so the plan's dollar value is probably too high."
    )
