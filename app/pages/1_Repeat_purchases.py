import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import retail
from app.theme import apply_theme, insight_card, style_chart

TEAL, INK, AMBER = "#178f83", "#17283f", "#e6a84b"
CHART = {"width": "stretch", "config": {"displayModeBar": False}}

st.set_page_config(page_title="Grahak Gyaan: repeat purchases", page_icon="◈", layout="wide")
apply_theme()


@st.cache_data(show_spinner="Training and testing the model on past orders...")
def load_results() -> dict:
    orders = retail.load_orders()
    test = retail.evaluate_on_test(orders)

    # Scores for the last day of data use every completed 90-day window.
    all_cutoffs = (*retail.TRAINING_CUTOFFS, retail.TEST_CUTOFF)
    latest_model = retail.fit_model(orders, all_cutoffs)
    background, _ = retail.snapshots(orders, all_cutoffs)
    rfm = retail.rfm_segments(orders)
    features = rfm[list(retail.FEATURES)]
    rfm["probability"] = latest_model.predict_proba(features)[:, 1]
    reasons = retail.explain(latest_model, background, features)
    # Two model inputs describe the gap since the last order; SHAP values add up, so show one effect.
    reasons["recency_days"] += reasons.pop("lapse")
    return {
        "orders": orders,
        "metrics": test["metrics"],
        "auc_range": test["auc_range"],
        "auc_gain_range": test["auc_gain_range"],
        "repeat_rate": test["repeat_rate"],
        "mean_probability": test["mean_probability"],
        "test_customers": len(test["customers"]),
        "calibration": retail.calibration_table(test["customers"]),
        "customers": rfm,
        "reasons": reasons,
    }


results = load_results()
orders, customers, reasons = results["orders"], results["customers"], results["reasons"]

st.markdown('<div class="eyebrow">Grahak Gyaan · Real orders</div>', unsafe_allow_html=True)
st.title("Who is likely to buy again?")
st.markdown(
    '<div class="subtitle">Real orders from a UK online gift retailer, December 2010 to December 2011. '
    "This is a separate dataset from the grocery households.</div>",
    unsafe_allow_html=True,
)

segments_tab, model_tab, customer_tab = st.tabs(["Customer segments", "How good is the model?", "Customer scores"])

with segments_tab:
    summary = retail.segment_summary(customers)
    purchases = orders[~orders["cancelled"]]
    cards = st.columns(4)
    cards[0].metric("Customers", f"{len(customers):,}")
    cards[1].metric("Orders", f"{len(purchases):,}")
    cards[2].metric("Net sales", f"£{orders['value'].sum() / 1e6:.2f}m", help="Product sales minus cancelled invoices, for orders with a customer ID.")
    cards[3].metric("Ordered on 2+ days", f"{customers['orders'].gt(1).mean():.0%}")

    shares = summary.rename(columns={"customer_share": "Share of customers", "spend_share": "Share of net spend"}).melt(
        id_vars="segment", value_vars=["Share of customers", "Share of net spend"], var_name="Measure", value_name="Share"
    )
    fig = px.bar(
        shares, x="segment", y="Share", color="Measure", barmode="group", text_auto=".0%",
        color_discrete_map={"Share of customers": INK, "Share of net spend": AMBER},
        title="Customers and spend by segment", labels={"segment": "Segment"},
    )
    fig = style_chart(fig, 400)
    fig.update_layout(legend_y=1.02, margin_t=80)
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, **CHART)
    st.dataframe(
        summary[["segment", "customers", "spend", "typical_recency", "typical_orders"]],
        width="stretch", hide_index=True,
        column_config={
            "segment": "Segment",
            "customers": st.column_config.NumberColumn("Customers", format="localized"),
            "spend": st.column_config.NumberColumn("Net spend (£)", format="%,.0f"),
            "typical_recency": st.column_config.NumberColumn("Median days since last order", format="%.0f"),
            "typical_orders": st.column_config.NumberColumn("Median order days", format="%.0f"),
        },
    )
    st.caption(
        "Segments use recency, frequency and money (RFM) scores from 1 to 5 as of 10 December 2011. "
        "The rules are chosen by hand; the names are shorthand, not tested customer types."
    )

with model_tab:
    st.caption(
        "The model learned from orders up to 9 September 2011, then predicted who would order between 10 September and 8 December. "
        f"It was tested on {results['test_customers']:,} customers."
    )
    model_row = results["metrics"].loc[retail.MODEL_NAME]
    baseline = results["metrics"].loc["Rank by net spend (baseline)"]
    low, high = results["auc_range"]
    gain_low, gain_high = results["auc_gain_range"]
    cards = st.columns(3)
    cards[0].markdown(insight_card("Ranking quality (ROC AUC)", f"{model_row['ROC AUC']:.3f}", f"95% range {low:.3f} to {high:.3f}; 0.5 is random"), unsafe_allow_html=True)
    cards[1].markdown(insight_card("Simple baseline: rank by spend", f"{baseline['ROC AUC']:.3f}", f"Model gain of {gain_low:.3f} to {gain_high:.3f} (95% range)"), unsafe_allow_html=True)
    cards[2].markdown(insight_card("Lift in the top 20%", f"{model_row['Lift in top 20%']:.2f}×", f"{results['repeat_rate']:.0%} of all customers ordered again"), unsafe_allow_html=True)
    st.write("")

    left, right = st.columns(2, gap="large")
    with left:
        table = results["calibration"]
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#718198", dash="dot"), name="Perfect match")
        fig.add_scatter(x=table["predicted"], y=table["actual"], mode="lines+markers", line=dict(color=TEAL), marker_size=9, name="Model")
        fig.update_layout(title="Predicted and actual repeat rate")
        fig = style_chart(fig, 400)
        fig.update_layout(legend_y=1.02, margin_t=80)
        fig.update_xaxes(title_text="Predicted chance", tickformat=".0%")
        fig.update_yaxes(title_text="Customers who ordered again", tickformat=".0%")
        st.plotly_chart(fig, **CHART)
    with right:
        influence = reasons.abs().mean().rename(index=retail.FEATURES).sort_values().rename_axis("Feature").reset_index(name="Influence")
        fig = px.bar(influence, x="Influence", y="Feature", title="What moves the scores most")
        fig.update_traces(marker_color=TEAL)
        fig = style_chart(fig, 400)
        fig.update_xaxes(title_text="Average SHAP size")
        fig.update_yaxes(title_text="")
        st.plotly_chart(fig, **CHART)
    st.caption(
        "Customers with low scores came back more often than predicted, probably because the test period covers the pre-Christmas rush. "
        "Several features overlap, such as total and recent orders, so their separate influence is approximate and not a cause."
    )

with customer_tab:
    st.caption(
        "Chance of ordering in the 90 days from 10 December 2011. The data ends there, so these scores cannot be checked. "
        "They are least certain for regular customers who have been quiet for months, because the model saw few of them. "
        "A low score does not show that an offer would help; that needs a campaign with a randomised control group."
    )
    chosen = st.multiselect("Segments", retail.SEGMENT_NAMES, default=["At risk"])
    listed = customers[customers["segment"].isin(chosen)].sort_values("spend", ascending=False)
    columns = ["segment", "probability", "spend", "orders", "recency_days"]
    st.dataframe(
        listed[columns].reset_index(), width="stretch", hide_index=True, height=330,
        column_config={
            "customer_id": st.column_config.NumberColumn("Customer", format="%d"),
            "segment": "Segment",
            "probability": st.column_config.ProgressColumn("Chance of ordering again", min_value=0, max_value=1, format="percent"),
            "spend": st.column_config.NumberColumn("Net spend (£)", format="%,.0f"),
            "orders": st.column_config.NumberColumn("Order days", format="%d"),
            "recency_days": st.column_config.NumberColumn("Days since last order", format="%d"),
        },
    )
    st.download_button(
        "Download this list", listed[columns].to_csv().encode("utf-8"), "customer_scores.csv", "text/csv",
        disabled=listed.empty, type="primary",
    )

    st.subheader("Why this score?")
    options = (listed if not listed.empty else customers.sort_values("spend", ascending=False)).index.tolist()
    customer_id = st.selectbox("Customer", options)
    person = customers.loc[customer_id]
    st.metric("Chance of ordering again", f"{person['probability']:.0%}")
    effect = reasons.loc[customer_id].rename("Effect").rename_axis("feature").reset_index()
    effect["Label"] = [f"{retail.FEATURES[name]}: {person[name]:,.0f}" for name in effect["feature"]]
    effect["Direction"] = effect["Effect"].ge(0).map({True: "Raises the score", False: "Lowers the score"})
    effect = effect.sort_values("Effect", key=abs)
    fig = px.bar(
        effect, x="Effect", y="Label", color="Direction",
        color_discrete_map={"Raises the score": TEAL, "Lowers the score": AMBER},
        category_orders={"Label": effect["Label"].tolist()[::-1]},
        title="Effect of each detail, compared with the average customer",
    )
    fig = style_chart(fig, 420)
    fig.update_layout(legend_y=1.02, margin_t=80)
    fig.update_xaxes(title_text="SHAP value (log-odds)")
    fig.update_yaxes(title_text="")
    st.plotly_chart(fig, **CHART)

st.caption(
    "Data: Chen, D. (2015), Online Retail, UCI Machine Learning Repository, doi.org/10.24432/C5BW33, CC BY 4.0. "
    "Cleaned and summarised to one row per invoice. Many of these customers are wholesalers."
)
