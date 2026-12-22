"""Build data/households.csv and data/coupon_mailings.csv from The Complete Journey.

Usage:
    git clone --depth 1 https://github.com/bradleyboehmke/completejourney
    pip install pyreadr
    python scripts/prepare_complete_journey.py completejourney/data
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
HISTORY_DAYS = 56
# Campaigns need a full purchase history before them and must finish inside 2017.
FIRST_START, LAST_END = pd.Timestamp("2017-03-01"), pd.Timestamp("2017-12-31")


def read(folder: Path, name: str) -> pd.DataFrame:
    import pyreadr

    return next(iter(pyreadr.read_r(str(folder / name)).values()))


def load_raw(folder: Path) -> dict[str, pd.DataFrame]:
    raw = {name: read(folder, f"{name}.rda") for name in (
        "demographics", "products", "campaigns", "campaign_descriptions", "coupons", "coupon_redemptions")}
    lines = read(folder, "transactions.rds")
    # Timestamps are stored in UTC; campaigns and redemptions use local dates.
    local = lines["transaction_timestamp"].dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    raw["lines"] = lines.assign(date=local.dt.tz_localize(None).dt.normalize())
    for column in ("start_date", "end_date"):
        raw["campaign_descriptions"][column] = pd.to_datetime(raw["campaign_descriptions"][column])
    raw["coupon_redemptions"]["redemption_date"] = pd.to_datetime(raw["coupon_redemptions"]["redemption_date"])
    return raw


def build_households(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per household with known demographics, with its 2017 shopping."""
    lines = raw["lines"].merge(raw["products"][["product_id", "brand"]], on="product_id", how="left")
    lines["store_brand"] = lines["sales_value"].where(lines["brand"].astype(str).eq("Private"), 0)
    grouped = lines.groupby("household_id")
    spend = grouped["sales_value"].sum()
    trips = grouped["basket_id"].nunique()
    discount = grouped["retail_disc"].sum()
    totals = pd.DataFrame({
        "annual_spend": spend.round(2),
        "trips": trips,
        "average_basket": (spend / trips).round(2),
        "discount_share": (discount / (spend + discount)).round(4),
        "store_brand_share": (grouped["store_brand"].sum() / spend).round(4),
        "campaigns_received": raw["campaigns"].groupby("household_id")["campaign_id"].nunique(),
        "coupons_redeemed": raw["coupon_redemptions"].groupby("household_id").size(),
    })
    people = raw["demographics"][["household_id", "age", "income", "household_size", "kids_count"]]
    households = people.merge(totals, left_on="household_id", right_index=True, how="left")
    counts = ["campaigns_received", "coupons_redeemed"]
    households[counts] = households[counts].fillna(0).astype(int)
    return households.sort_values("household_id", key=lambda ids: ids.astype(int))


def build_mailings(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per household and campaign. Features use only days before the campaign starts."""
    lines, redemptions = raw["lines"], raw["coupon_redemptions"]
    campaigns = raw["campaign_descriptions"].query("start_date >= @FIRST_START and end_date <= @LAST_END")
    rows = []
    for campaign in campaigns.sort_values("start_date").itertuples():
        sent = raw["campaigns"].query("campaign_id == @campaign.campaign_id")["household_id"].astype(str)
        table = pd.DataFrame(index=pd.Index(sent, name="household_id"))
        start = campaign.start_date
        recent = lines[(lines["date"] < start) & (lines["date"] >= start - pd.Timedelta(days=HISTORY_DAYS))]
        products = raw["coupons"].query("campaign_id == @campaign.campaign_id")["product_id"].unique()
        grouped = recent.groupby("household_id")
        spend, discount = grouped["sales_value"].sum(), grouped["retail_disc"].sum()
        table["recent_spend"] = spend.round(2)
        table["recent_trips"] = grouped["basket_id"].nunique()
        table["recent_discount_share"] = (discount / (spend + discount).replace(0, np.nan)).round(4)
        table["recent_coupon_product_spend"] = (
            recent[recent["product_id"].isin(products)].groupby("household_id")["sales_value"].sum().round(2))
        earlier = raw["campaign_descriptions"].query("start_date < @start")["campaign_id"]
        table["past_campaigns"] = (
            raw["campaigns"][raw["campaigns"]["campaign_id"].isin(earlier)].groupby("household_id").size())
        table["past_redemptions"] = redemptions[redemptions["redemption_date"] < start].groupby("household_id").size()
        used = redemptions.query("campaign_id == @campaign.campaign_id").groupby("household_id").size()
        table["coupons_used"] = used
        table = table.fillna(0).reset_index()
        table["redeemed"] = (table["coupons_used"] > 0).astype(int)
        table.insert(1, "campaign_id", campaign.campaign_id)
        table.insert(2, "campaign_type", str(campaign.campaign_type)[-1])
        table.insert(3, "start_date", start.date())
        table.insert(4, "end_date", campaign.end_date.date())
        rows.append(table)
    mailings = pd.concat(rows, ignore_index=True)
    whole = ["recent_trips", "past_campaigns", "past_redemptions", "coupons_used"]
    mailings[whole] = mailings[whole].astype(int)
    return mailings


def main(folder: str) -> None:
    raw = load_raw(Path(folder))
    households, mailings = build_households(raw), build_mailings(raw)
    households.to_csv(DATA / "households.csv", index=False)
    mailings.to_csv(DATA / "coupon_mailings.csv", index=False)
    coupon_lines = raw["lines"].query("coupon_disc > 0")
    print(f"{len(households):,} households; {len(mailings):,} mailings, {mailings['redeemed'].mean():.1%} redeemed")
    print(f"Average coupon discount per discounted line: ${(coupon_lines['coupon_disc'] + coupon_lines['coupon_match_disc']).mean():.2f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
