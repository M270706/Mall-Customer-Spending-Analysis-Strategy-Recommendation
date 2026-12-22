# Grahak Gyaan: Customer Insights from Real Shopping Data

Grahak Gyaan explores how real customers shop, who redeems coupons and who orders again. It is an academic and portfolio project with a Streamlit dashboard, not a production system.

> The first version used the 200-row Mall Customers dataset. That dataset and the analysis built on it have been replaced with real purchase data. The original Word, PDF and PowerPoint files in `deliverables/` still describe the first version.

## Key results

| Question | Result |
|---|---|
| Can age, income and family size predict spend? | Barely: R² about 0.03 |
| Who will redeem a mailed coupon? | ROC AUC 0.809 on later campaigns; best simple baseline 0.754 |
| Who will order again within 90 days? (separate retailer) | ROC AUC 0.743; spend ranking 0.713 |

## Household data

[The Complete Journey](https://github.com/bradleyboehmke/completejourney) (84.51°) covers a year of grocery shopping by 2,469 frequent-shopper households in 2017, with coupon campaigns.

- `data/households.csv`: 801 households with known age and income, with spend, trips, basket size, discounts and coupon use.
- `data/coupon_mailings.csv`: 5,296 household-campaign pairs from the 18 campaigns that started from March and ended by December 2017.

To rebuild both files, follow the steps at the top of `scripts/prepare_complete_journey.py`.

## Coupon model

- **Features:** spend, trips, discounts and purchases of the couponed products in the 56 days before a campaign, plus earlier campaigns and redemptions.
- **No future data:** training campaigns end before the validation or test campaigns start.
- **Model choice:** logistic regression beat random forest and gradient boosting on an August to September campaign (ROC AUC 0.785, 0.756 and 0.749). It was then scored on the test campaigns.

| Test: 1,653 mailings, October to December | ROC AUC | PR AUC | Lift in top 20% |
|---|---:|---:|---:|
| Logistic regression | 0.809 | 0.533 | 2.96× |
| Rank by past redemptions | 0.754 | 0.418 | 2.69× |
| Rank by recent spend | 0.644 | 0.230 | 1.49× |

16% of test mailings were redeemed. The model's highest scores are too confident, so it is better used as a ranking.

## Coupon strategy

A mailing pays off when `redemption rate × (extra profit − coupon cost)` is more than the mailing cost. With a $0.50 mailing, a $3.85 coupon cost and $10 extra profit, the break-even redemption rate is 8.1%.

| Policy on the test campaigns | Mailings | Redeemed | Net value |
|---|---:|---:|---:|
| Everyone mailed | 1,653 | 266 | $809 |
| Spend groups above break-even | 1,079 | 217 | $795 |
| Model above break-even | 983 | 235 | $954 |

Redemptions are real, but the mailing cost and extra profit are assumptions and the coupon cost is a rough estimate. Change them in the dashboard. This replaces the first version's fixed payoff matrix, which could not justify its own discount advice.

## K-means groups

Households are grouped by trips, basket size and discount share. Three groups gave the best silhouette score, but it is only 0.279: the groups overlap and are a summary, not distinct customer types.

## Repeat-purchase model (real orders)

The **Repeat purchases** page answers one question: who is likely to order again in the next 90 days?

- **Data:** [UCI Online Retail](https://doi.org/10.24432/C5BW33), 541,909 invoice lines from a UK online gift retailer, December 2010 to December 2011. It is separate from the grocery households.
- **Cleaning:** removes duplicate lines, lines without a customer ID, fees and postage, and zero prices. Cancellations are netted against spend. The result is 21,785 invoices from 4,362 customers.
- **Segments:** recency, frequency and money (RFM) scores with hand-written rules. "Champions" are 28% of customers and 69% of net spend.
- **No future data in features:** features use only orders before a cutoff date, and training label windows end before the test period begins.
- **Model choice:** logistic regression, random forest and gradient boosting were compared on a later validation period. Logistic regression had the best ROC AUC (0.758) and is easy to explain.

| Test period: 10 Sep to 8 Dec 2011 (3,368 customers) | ROC AUC | PR AUC | Lift in top 20% |
|---|---:|---:|---:|
| Logistic regression | 0.743 | 0.811 | 1.56× |
| Ranking customers by net spend | 0.713 | 0.775 | 1.50× |

The ROC AUC gain over the simple ranking is modest: 0.021 to 0.042 (95% bootstrap range). 57% of customers ordered again, so PR AUC starts from 0.57, not 0.

**Limits**
- The first version was also scored on the test period (ROC AUC 0.741). Reviewing its scores led to two changes: counting order days instead of invoices, and a feature for regular customers who go quiet. The changes were chosen on validation data, but the test period was therefore viewed twice.
- One year of data cannot separate seasonality from behaviour. Low-scored customers came back more often than predicted in the pre-Christmas test period.
- Few regular customers had gone quiet in the training periods, so their scores are uncertain.
- A low score does not mean an offer would help. That needs a campaign with a randomised control group.

The cleaned invoices are in `data/online_retail_orders.csv.gz`. To rebuild them, download the raw file from UCI and run `python scripts/prepare_online_retail.py "Online Retail.xlsx"` (install `openpyxl` first for .xlsx).

## Dashboard

- **At a glance** and **Compare groups:** spend, trips, baskets and coupon use, with filters.
- **K-means & personas:** group diagnostics and profiles.
- **Coupon model:** test results, calibration and what moves the score.
- **Coupon strategy:** adjustable costs, break-even rate and policy comparison.
- **Household list:** search and CSV download.
- **Repeat purchases** (separate page): RFM segments, scores and SHAP explanations.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/dashboard.py
```

Run the tests with `python -m unittest discover -s tests`.

## Limitations

- Households were not mailed at random, so redemption does not prove a coupon caused extra sales. That needs a randomised control group.
- The households are frequent shoppers at one chain, over one year.
- Demographics are known for only 801 of 2,469 households.

## Credits

- Original project (Semester IV, 2025–26): Mehi Manswa Bhagat and Dipanshu Yadav.
- Online Retail data: Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33. Licensed under CC BY 4.0; cleaned and summarised to one row per invoice here.
- The Complete Journey: 84.51°, from the `completejourney` R package by Brad Boehmke and Steven M. Mortimer (CC0). Summarised to household and mailing level here.
