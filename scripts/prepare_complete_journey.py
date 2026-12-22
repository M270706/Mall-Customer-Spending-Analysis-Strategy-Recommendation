"""Build data/coupon_mailings.csv and data/campaign_choices.csv from The Complete Journey.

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
# The coupon plan covers three overlapping campaigns, decided on the day the first one starts.
PLAN_DAY, PLAN_CAMPAIGNS = pd.Timestamp("2017-10-04"), ("16", "17", "18")


def read(folder: Path, name: str) -> pd.DataFrame:
    import pyreadr

    return next(iter(pyreadr.read_r(str(folder / name)).values()))


def load_raw(folder: Path) -> dict[str, pd.DataFrame]:
    raw = {name: read(folder, f"{name}.rda") for name in (
        "campaigns", "campaign_descriptions", "coupons", "coupon_redemptions")}
    lines = read(folder, "transactions.rds")
    # Timestamps are stored in UTC; campaigns and redemptions use local dates.
    local = lines["transaction_timestamp"].dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    raw["lines"] = lines.assign(date=local.dt.tz_localize(None).dt.normalize())
    for name in ("campaigns", "campaign_descriptions", "coupons", "coupon_redemptions"):
        raw[name]["campaign_id"] = raw[name]["campaign_id"].astype(str)
    for column in ("start_date", "end_date"):
        raw["campaign_descriptions"][column] = pd.to_datetime(raw["campaign_descriptions"][column])
    raw["coupon_redemptions"]["redemption_date"] = pd.to_datetime(raw["coupon_redemptions"]["redemption_date"])
    return raw


def household_features(raw: dict[str, pd.DataFrame], ids, campaign_id: str, day: pd.Timestamp) -> pd.DataFrame:
    """Describe households for one campaign, using only days before `day`."""
    lines, sent, redemptions = raw["lines"], raw["campaigns"], raw["coupon_redemptions"]
    table = pd.DataFrame(index=pd.Index(ids, name="household_id"))
    recent = lines[(lines["date"] < day) & (lines["date"] >= day - pd.Timedelta(days=HISTORY_DAYS))]
    products = raw["coupons"].query("campaign_id == @campaign_id")["product_id"].unique()
    grouped = recent.groupby("household_id")
    spend, discount = grouped["sales_value"].sum(), grouped["retail_disc"].sum()
    table["recent_spend"] = spend.round(2)
    table["recent_trips"] = grouped["basket_id"].nunique()
    table["recent_discount_share"] = (discount / (spend + discount).replace(0, np.nan)).round(4)
    table["recent_coupon_product_spend"] = (
        recent[recent["product_id"].isin(products)].groupby("household_id")["sales_value"].sum().round(2))
    earlier = raw["campaign_descriptions"].query("start_date < @day")["campaign_id"]
    table["past_campaigns"] = sent[sent["campaign_id"].isin(earlier)].groupby("household_id").size()
    table["past_redemptions"] = redemptions[redemptions["redemption_date"] < day].groupby("household_id").size()
    table = table.fillna(0)
    whole = ["recent_trips", "past_campaigns", "past_redemptions"]
    table[whole] = table[whole].astype(int)
    return table


def coupons_used(raw: dict[str, pd.DataFrame], campaign_id: str, ids) -> np.ndarray:
    used = raw["coupon_redemptions"].query("campaign_id == @campaign_id").groupby("household_id").size()
    return used.reindex(ids, fill_value=0).to_numpy()


def build_mailings(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per household and campaign it was mailed, for training and testing."""
    campaigns = raw["campaign_descriptions"].query("start_date >= @FIRST_START and end_date <= @LAST_END")
    rows = []
    for campaign in campaigns.sort_values("start_date").itertuples():
        ids = raw["campaigns"].query("campaign_id == @campaign.campaign_id")["household_id"].astype(str).to_numpy()
        table = household_features(raw, ids, campaign.campaign_id, campaign.start_date)
        table.insert(0, "campaign_id", campaign.campaign_id)
        table.insert(1, "campaign_type", str(campaign.campaign_type)[-1])
        table.insert(2, "start_date", campaign.start_date.date())
        table.insert(3, "end_date", campaign.end_date.date())
        table["coupons_used"] = coupons_used(raw, campaign.campaign_id, ids)
        table["redeemed"] = (table["coupons_used"] > 0).astype(int)
        rows.append(table.reset_index())
    return pd.concat(rows, ignore_index=True)


def build_choices(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every household paired with each of the three October campaigns, as known on the planning day."""
    sent = raw["campaigns"]
    ids = sorted(sent[sent["campaign_id"].isin(PLAN_CAMPAIGNS)]["household_id"].astype(str).unique(), key=int)
    types = raw["campaign_descriptions"].set_index("campaign_id")["campaign_type"]
    rows = []
    for campaign_id in PLAN_CAMPAIGNS:
        table = household_features(raw, ids, campaign_id, PLAN_DAY)
        table.insert(0, "campaign_id", campaign_id)
        table.insert(1, "campaign_type", str(types[campaign_id])[-1])
        # What really happened, kept only to check the plan afterwards.
        mailed = set(sent.query("campaign_id == @campaign_id")["household_id"].astype(str))
        table["mailed"] = [int(household in mailed) for household in ids]
        table["redeemed"] = (coupons_used(raw, campaign_id, ids) > 0).astype(int)
        rows.append(table.reset_index())
    return pd.concat(rows, ignore_index=True)


def main(folder: str) -> None:
    raw = load_raw(Path(folder))
    mailings, choices = build_mailings(raw), build_choices(raw)
    mailings.to_csv(DATA / "coupon_mailings.csv", index=False)
    choices.to_csv(DATA / "campaign_choices.csv", index=False)
    coupon_lines = raw["lines"].query("coupon_disc > 0")
    print(f"{len(mailings):,} mailings, {mailings['redeemed'].mean():.1%} redeemed")
    print(f"{choices['household_id'].nunique():,} households x {len(PLAN_CAMPAIGNS)} campaigns to plan")
    print(f"Average coupon discount per discounted line: ${(coupon_lines['coupon_disc'] + coupon_lines['coupon_match_disc']).mean():.2f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
