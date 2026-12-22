# Grahak Gyaan — Mall Customer Segmentation & Spending Analysis

Grahak Gyaan is an academic and portfolio project exploring mall customer profiles, spending-score bands, exploratory K-means clustering and an interactive Streamlit dashboard.

> Scope: an exploratory analysis of 200 mall records, plus a repeat-purchase model on 21,785 real invoices from an online retailer. Neither is a production system.

## Repeat-purchase model (real orders)

The **Repeat purchases** page answers one question: who is likely to order again in the next 90 days?

- **Data:** [UCI Online Retail](https://doi.org/10.24432/C5BW33), 541,909 invoice lines from a UK online gift retailer, December 2010 to December 2011. It is unrelated to the mall dataset.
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

- **At a glance:** customer counts, average age/income/score and distribution charts.
- **Compare groups:** compare manually defined Low, Medium and High spending-score bands.
- **K-means & personas:** compare k=2–6 using WCSS and silhouette, inspect cluster scatter, descriptive personas and illustrative experiments.
- **Discount strategy:** set the payoff matrix and purchase chances, then compare the expected payoff of discounting each score band.
- **Customer list:** search by customer ID, sort records and export filtered data to CSV.

The original dashboard views and customer filtering/export workflow are retained.

## Mall dataset

`data/Mall_Customers.csv` contains 200 records: CustomerID, Gender, Age, Annual Income (k$), and Spending Score (1-100). CustomerID is excluded from model features. There is no transaction history, visit dates, campaign exposure/response, revenue, margin or customer lifetime value.

## Mall analysis

### Spending-score bands
Low: 1–39; Medium: 40–69; High: 70–100. These are manually chosen descriptive cutoffs, not natural customer types or value tiers.

### K-means
Age, Annual Income and Spending Score are standardised before fitting. Candidate k values 2–6 are compared using inertia/WCSS and silhouette score. Repeated-fit agreement is inspected with Adjusted Rand Index (ARI). The recorded notebook run selected k=6 with silhouette 0.427 and high repeated-fit agreement. Cluster IDs are arbitrary, not ranks. Silhouette and ARI are diagnostics, not proof of business usefulness.

### Personas
Dashboard persona labels summarise each cluster's average age, income and spending score as younger/older (median age), low/mid/high income (quartiles) and low/mid/high spending (the score-band cutoffs). They are descriptive shorthand, not validated demographic identities or predictive customer types. Inspect the numerical profile before interpreting them.

### Discount strategy
`app/payoff.py` compares two actions for each score band using expected payoff:

| Action | Customer buys | Customer doesn't buy |
|---|---:|---:|
| No Discount | +80 | 0 |
| Discount | +50 | -10 |

No Discount pays more in both columns, so a discount is worthwhile only if it raises the chance of buying enough. The model therefore also needs a purchase chance with and without a discount for each band, and reports the break-even chance.

All payoffs and purchase chances are assumptions. The default chances were picked to illustrate the report's strategy (No Discount for High, Discount for Low and Medium), so matching it is not evidence. This is an expected-payoff decision model inspired by game theory; it does not model customers as strategic players or compute an equilibrium.

### Model evaluation
Regression compares mean baseline, linear regression and shallow decision tree. The target is recorded spending score; metrics include cross-validation MAE and held-out MAE, RMSE and R². Recorded results: tree MAE 13.37 and R² 0.148; mean baseline MAE 18.67.

Classification compares a most-frequent baseline and shallow decision tree for the manually defined score bands. Recorded test accuracy was 85% and macro F1 0.841. This reproduces chosen labels, not future purchases. Results are based on a small holdout split.

## Business interpretation

Persona-linked ideas are hypotheses, not proven recommendations. The dataset cannot establish campaign lift, incremental revenue, profitability or lifetime value. A meaningful campaign evaluation needs exposure, response, transactions, costs and margins, ideally with a randomised holdout.

## Project structure

```text
app/ dashboard.py, data_validation.py, segmentation.py, payoff.py, retail.py, theme.py
     pages/1_Repeat_purchases.py
data/ Mall_Customers.csv, online_retail_orders.csv.gz
notebooks/ customer_segmentation_analysis.ipynb, repeat_purchase_model.ipynb
scripts/ prepare_online_retail.py
tests/ test_data_validation.py, test_segmentation.py, test_payoff.py, test_retail.py, test_dashboard.py, test_notebook.py
deliverables/ updated Markdown report and existing presentation files
```

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/dashboard.py
```

Run tests: `python -m unittest discover -s tests -v`

## Limitations and next steps

The dataset is small and static; no future behaviour or campaign impact can be inferred. Clustering depends on feature choices, scaling and initialisation. Future work should use larger representative data with transaction, temporal, campaign and financial outcomes, and validate marketing experiments.

See `deliverables/Grahak_Gyaan_Report_Updated.md` for the expanded report.

## Credits

- Original project (Semester IV, 2025–26): Mehi Manswa Bhagat and Dipanshu Yadav.
- Online Retail data: Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33. Licensed under CC BY 4.0; cleaned and summarised to one row per invoice here.
