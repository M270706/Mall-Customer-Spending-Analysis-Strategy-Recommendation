import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import coupons
from app.households import AGE_ORDER, INCOME_ORDER, SIZE_ORDER, SPEND_BANDS, load_households
from app.segmentation import build_cluster_analysis
from app.theme import apply_theme, insight_card, style_chart

BAND_COLORS = {"Low": "#8fa3bf", "Medium": "#e6a84b", "High": "#40b89b"}
CLUSTER_COLORS = ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9"]
CLUSTER_SYMBOLS = ["circle", "square", "diamond", "triangle-up", "x", "star"]
TEAL, INK = "#178f83", "#17283f"
CHART = {"width": "stretch", "config": {"displayModeBar": False}}
VIEWS = ["At a glance", "Compare groups", "K-means & personas", "Coupon model", "Coupon strategy", "Household list"]

st.set_page_config(page_title="Grahak Gyaan", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
apply_theme()

cached_households = st.cache_data(load_households)
cached_clusters = st.cache_data(build_cluster_analysis)


@st.cache_data(show_spinner="Training and testing the coupon model...")
def cached_coupon_results() -> dict:
    return coupons.evaluate_on_test(coupons.load_mailings())


try:
    households = cached_households()
except (FileNotFoundError, ValueError) as error:
    st.error(f"Unable to load the household dataset: {error}")
    st.stop()

with st.sidebar:
    st.markdown('<div class="brand-mark">GRAHAK<span class="brand-dot"> GYAAN</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Narrow your view</div>', unsafe_allow_html=True)
    st.caption("Filters apply to every view except the two coupon views.")
    ages = st.multiselect("Age group", AGE_ORDER, default=AGE_ORDER)
    lowest, highest = st.select_slider("Income range ($)", INCOME_ORDER, value=(INCOME_ORDER[0], INCOME_ORDER[-1]))
    sizes = st.multiselect("People in household", SIZE_ORDER, default=SIZE_ORDER)
    bands = st.multiselect("Spend group", SPEND_BANDS, default=SPEND_BANDS, help="Three equal-sized groups by 2017 spend.")
    st.divider()
    st.caption(f"{len(households):,} households")
    st.caption("Data: The Complete Journey, 84.51°")

incomes = INCOME_ORDER[INCOME_ORDER.index(lowest): INCOME_ORDER.index(highest) + 1]
filtered = households[
    households["age"].isin(ages) & households["income"].isin(incomes)
    & households["household_size"].isin(sizes) & households["spend_band"].isin(bands)
].copy()

st.markdown('<div class="eyebrow">Grahak Gyaan · Real household shopping</div>', unsafe_allow_html=True)
st.title("A closer look at your customers.")
st.markdown(
    '<div class="subtitle">A year of real grocery purchases and coupon campaigns from frequent shoppers, 2017.</div>',
    unsafe_allow_html=True,
)
page = st.radio("Choose a view", VIEWS, horizontal=True, label_visibility="collapsed")

if filtered.empty and not page.startswith("Coupon"):
    st.info("No households match these filters. Widen your age, income, household size or spend selection.")
    st.stop()

if page == "At a glance":
    cards = st.columns(4)
    cards[0].metric("Households", f"{len(filtered):,}")
    cards[1].metric("Median annual spend", f"${filtered['annual_spend'].median():,.0f}")
    cards[2].metric("Median trips a year", f"{filtered['trips'].median():,.0f}")
    cards[3].metric("Redeemed a coupon", f"{filtered['coupons_redeemed'].gt(0).mean():.0%}")

    left, right = st.columns(2, gap="large")
    with left:
        by_income = filtered.groupby("income", observed=True)["annual_spend"].agg(["median", "size"]).reset_index()
        fig = px.bar(by_income, x="median", y="income", title="Median annual spend by income", text_auto="$,.0f",
                     hover_data={"size": True}, labels={"median": "Median spend ($)", "income": "", "size": "Households"},
                     category_orders={"income": INCOME_ORDER})
        fig.update_traces(marker_color=TEAL)
        st.plotly_chart(style_chart(fig, 460), **CHART)
    with right:
        fig = px.scatter(filtered, x="trips", y="average_basket", color="spend_band", color_discrete_map=BAND_COLORS,
                         category_orders={"spend_band": SPEND_BANDS}, log_x=True, log_y=True, opacity=0.75,
                         hover_name="household_id", hover_data={"annual_spend": ":$,.0f"}, title="Trips and basket size",
                         labels={"trips": "Trips in 2017 (log scale)", "average_basket": "Average basket, $ (log scale)",
                                 "spend_band": "Spend group", "annual_spend": "Annual spend"})
        fig = style_chart(fig, 460)
        fig.update_layout(legend_y=1.02, margin_t=80)
        fig.update_xaxes(tickvals=[20, 50, 100, 200, 500])
        fig.update_yaxes(tickvals=[5, 10, 20, 50, 100])
        st.plotly_chart(fig, **CHART)

    st.subheader("A few quick observations")
    top = filtered.nlargest(max(1, round(len(filtered) * 0.2)), "annual_spend")["annual_spend"].sum() / filtered["annual_spend"].sum()
    cards = st.columns(3)
    cards[0].markdown(insight_card("Top 20% of households", f"{top:.0%} of spend", "Share of spend in this view"), unsafe_allow_html=True)
    cards[1].markdown(insight_card("Median basket", f"${filtered['average_basket'].median():,.2f}", "Average spend per trip"), unsafe_allow_html=True)
    cards[2].markdown(insight_card("Store brands", f"{filtered['store_brand_share'].median():.0%} of spend", "Median household"), unsafe_allow_html=True)
    st.caption("Some income groups are very small, such as 5 households at 200-249K, so their medians are uncertain.")

elif page == "Compare groups":
    st.subheader("Compare spend groups")
    st.caption("Groups split all 801 households into three equal parts by 2017 spend. Heavier shoppers were also mailed more campaigns.")
    summary = filtered.groupby("spend_band", observed=False).agg(
        Households=("household_id", "size"), Spend=("annual_spend", "median"), Trips=("trips", "median"),
        Basket=("average_basket", "median"), Discount=("discount_share", "median"),
        Campaigns=("campaigns_received", "median"), Redeemed=("coupons_redeemed", lambda values: values.gt(0).mean()),
    ).reset_index()
    for column, field, title, style in zip(
        st.columns(3, gap="large"), ("Trips", "Basket", "Redeemed"),
        ("Median trips a year", "Median basket ($)", "Redeemed at least one coupon"), (",.0f", "$,.0f", ".0%"),
    ):
        fig = px.bar(summary, x="spend_band", y=field, color="spend_band", color_discrete_map=BAND_COLORS, title=title,
                     text_auto=style, category_orders={"spend_band": SPEND_BANDS}, labels={"spend_band": "Spend group", field: ""})
        fig = style_chart(fig, 340)
        fig.update_layout(showlegend=False)
        fig.update_yaxes(tickformat=style)
        column.plotly_chart(fig, **CHART)
    st.dataframe(summary, width="stretch", hide_index=True, column_config={
        "spend_band": "Spend group",
        "Spend": st.column_config.NumberColumn("Median spend ($)", format="%.0f"),
        "Trips": st.column_config.NumberColumn("Median trips", format="%.0f"),
        "Basket": st.column_config.NumberColumn("Median basket ($)", format="%.2f"),
        "Discount": st.column_config.NumberColumn("Median discount share", format="percent"),
        "Campaigns": st.column_config.NumberColumn("Median campaigns received", format="%.0f"),
        "Redeemed": st.column_config.NumberColumn("Redeemed a coupon", format="percent"),
    })

elif page == "K-means & personas":
    st.subheader("Explore K-means groups")
    st.caption("Groups use trips, basket size and discount share across all 801 households. Filters change who is shown, not the groups.")
    analysis = cached_clusters(households)
    best_k, diagnostics = analysis["best_k"], analysis["diagnostics"]
    names = [f"Cluster {number}" for number in range(best_k)]
    cards = st.columns(3)
    cards[0].metric("Groups selected", best_k, help="The highest silhouette score among 2 to 6 groups.")
    cards[1].metric("Silhouette score", f"{analysis['silhouette']:.3f}", help="Closer to 1 means clearer separation.")
    cards[2].metric("Refit agreement (ARI)", f"{analysis['stability_ari']:.3f}", help="1 means a refit gave identical groups.")
    st.info("The separation is weak: shopping habits vary gradually, so these groups are a convenient summary, not distinct customer types.")
    for column, measure, title in zip(st.columns(2, gap="large"), ("Inertia (WCSS)", "Silhouette score"),
                                      ("Elbow check: lower is tighter", "Silhouette check: higher is clearer")):
        fig = px.line(diagnostics, x="Clusters", y=measure, markers=True, title=title, labels={"Clusters": "Number of groups"})
        fig.update_traces(line_color=TEAL, marker_size=8)
        fig.add_vline(x=best_k, line_dash="dot", line_color="#718198")
        fig = style_chart(fig, 300)
        fig.update_xaxes(dtick=1)
        column.plotly_chart(fig, **CHART)
    shown = analysis["households"].loc[filtered.index].copy()
    shown["Cluster"] = "Cluster " + shown["cluster"].astype(str)
    fig = px.scatter(shown, x="trips", y="average_basket", color="Cluster", symbol="Cluster", log_x=True, log_y=True,
                     color_discrete_map=dict(zip(names, CLUSTER_COLORS)), symbol_map=dict(zip(names, CLUSTER_SYMBOLS)),
                     category_orders={"Cluster": names}, hover_name="household_id", hover_data={"discount_share": ":.0%"},
                     title="Households by K-means group", labels={
                         "trips": "Trips in 2017 (log scale)", "average_basket": "Average basket, $ (log scale)", "discount_share": "Discount share"})
    fig.update_traces(marker_size=8)
    fig = style_chart(fig, 460)
    fig.update_layout(legend_y=1.02, margin_t=80)
    fig.update_xaxes(tickvals=[20, 50, 100, 200, 500])
    fig.update_yaxes(tickvals=[5, 10, 20, 50, 100])
    st.plotly_chart(fig, **CHART)
    st.subheader("Group profiles")
    st.dataframe(analysis["personas"], width="stretch", hide_index=True, column_config={
        "Median trips": st.column_config.NumberColumn(format="%.0f"),
        "Median basket ($)": st.column_config.NumberColumn(format="%.2f"),
        "Median discount share": st.column_config.NumberColumn(format="percent"),
        "Median annual spend ($)": st.column_config.NumberColumn(format="%.0f"),
        "Redeemed a coupon": st.column_config.NumberColumn(format="percent"),
    })

elif page == "Coupon model":
    results = cached_coupon_results()
    metrics, test = results["metrics"], results["mailings"]
    st.subheader("Who will redeem a mailed coupon?")
    st.caption(
        f"The model learned from campaigns that ended before October 2017, then scored {len(test):,} mailings from the four campaigns "
        "that ran between October and December. It uses all mailed households, not only those with known demographics."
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
                     color_discrete_map={"Raises the chance": TEAL, "Lowers the chance": "#e6a84b"},
                     category_orders={"Detail": weights["Detail"].tolist()[::-1]}, labels={"Weight": "Weight", "Detail": ""})
        fig = style_chart(fig, 400)
        fig.update_layout(legend_y=1.02, margin_t=80)
        st.plotly_chart(fig, **CHART)
    st.dataframe(metrics.round(3), width="stretch")
    st.caption("Details that overlap, such as spend and trips, share their effect, so single weights are approximate and are not causes. "
        "The highest scores are too confident: treat them as a ranking more than an exact chance.")

elif page == "Coupon strategy":
    results = cached_coupon_results()
    st.subheader("Is a coupon mailing worth it?")
    st.caption(
        "Redemption rates are real. The mailing cost and extra profit are assumptions, because the data has neither. "
        "Extra profit means profit that would not have happened without the coupon, before the coupon's cost."
    )
    inputs = st.columns(3)
    mailing_cost = inputs[0].number_input("Cost per mailing ($)", 0.0, 20.0, 0.50, 0.10, key="mailing_cost")
    coupon_cost = inputs[1].number_input("Coupon cost per redeeming household ($)", 0.0, 50.0, coupons.AVERAGE_COUPON_COST, 0.25, key="coupon_cost",
                                         help="Default: about 2.7 coupons at an average of $1.41, estimated from the data.")
    extra_profit = inputs[2].number_input("Extra profit per redeeming household ($)", 0.0, 200.0, 10.0, 1.0, key="extra_profit")
    costs = (mailing_cost, coupon_cost, extra_profit)
    training, test = results["training"], results["mailings"]
    needed = coupons.break_even_rate(*costs)
    if needed is None:
        st.warning("Each redemption costs at least as much as it earns, so no mailing can pay off.")
    else:
        st.info(f"A mailing pays off when more than {needed:.1%} of households redeem.")

    st.markdown('<div class="section-label">Decision by spend before the campaign</div>', unsafe_allow_html=True)
    decisions = coupons.band_decisions(coupons.add_bands(training, training), *costs)
    for card, (band, row) in zip(st.columns(3), decisions.iterrows()):
        card.markdown(insight_card(f"{band} recent spend", row["Decision"], f"{row['Rate']:.1%} redeemed; {row['Value per mailing']:+.2f} dollars per mailing"), unsafe_allow_html=True)
    st.caption(f"Rates come from {len(training):,} mailings in campaigns that ended before October 2017.")

    policies = coupons.compare_policies(training, test, *costs)
    fig = px.bar(policies, x="Value", y="Policy", text_auto="$,.0f", title="Value on the October to December campaigns",
                 category_orders={"Policy": policies["Policy"].tolist()}, labels={"Value": "Net value ($)", "Policy": ""})
    fig.update_traces(marker_color=TEAL)
    st.plotly_chart(style_chart(fig, 300), **CHART)
    st.dataframe(policies, width="stretch", hide_index=True, column_config={"Value": st.column_config.NumberColumn("Net value ($)", format="%.0f")})
    st.caption(
        "The rules were set on earlier campaigns and scored on actual later redemptions. Redeeming a coupon does not prove it caused extra sales: "
        "households were not mailed at random. Measuring real extra profit needs a randomised control group."
    )

elif page == "Household list":
    st.subheader("Household list")
    st.caption("Search, sort or download the households that match your filters.")
    search = st.text_input("Find a household ID", placeholder="For example, 1238")
    listing = filtered.drop(columns="kids_count")
    if search.strip():
        listing = listing[listing["household_id"].str.contains(search.strip(), regex=False)]
    listing = listing.sort_values("annual_spend", ascending=False)
    st.dataframe(listing, width="stretch", hide_index=True, height=470, column_config={
        "household_id": "Household", "age": "Age", "income": "Income ($)", "household_size": "People",
        "annual_spend": st.column_config.NumberColumn("Annual spend ($)", format="%.2f"),
        "trips": "Trips", "average_basket": st.column_config.NumberColumn("Average basket ($)", format="%.2f"),
        "discount_share": st.column_config.NumberColumn("Discount share", format="percent"),
        "store_brand_share": st.column_config.NumberColumn("Store brand share", format="percent"),
        "campaigns_received": "Campaigns", "coupons_redeemed": "Coupons redeemed", "spend_band": "Spend group",
    })
    st.download_button("Download these records", listing.to_csv(index=False).encode("utf-8"), "filtered_households.csv",
                       "text/csv", disabled=listing.empty, type="primary")
    st.caption(f"Showing {len(listing):,} of {len(households):,} households.")
