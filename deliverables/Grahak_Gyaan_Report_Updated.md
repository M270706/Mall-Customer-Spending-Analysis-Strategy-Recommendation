# Grahak Gyaan — Updated Project Report

## 1. Abstract
This project analyses 200 mall customer records using exploratory data analysis, spending-score band comparisons, supervised baseline models and K-means clustering. An interactive Streamlit dashboard supports profile exploration, cluster diagnostics and descriptive persona summaries.

## 2. Dataset and scope
The dataset contains CustomerID, Gender, Age, Annual Income (k$) and Spending Score (1-100). CustomerID is an identifier and is excluded from model features. The data has no transaction history, visit dates, campaign exposure, response, revenue, margin or customer lifetime value. Conclusions therefore apply only to this dataset.

## 3. Data preparation
The validation module checks required columns, missing values, blank or duplicate customer IDs, non-numeric values and numeric bounds. Plausible outliers are not automatically removed. Spending-score bands are Low (1–39), Medium (40–69) and High (70–100); these are descriptive cutoffs, not learned clusters.

## 4. K-means methodology
Age, Annual Income and Spending Score are standardised with StandardScaler. K-means is fitted for k=2 to k=6 with a fixed random seed and multiple initialisations. Inertia (WCSS) and silhouette scores are inspected. Repeated-fit agreement is assessed with Adjusted Rand Index (ARI). In the recorded notebook run, k=6 had the highest silhouette score (0.427), and repeated fits had high agreement (mean ARI 0.999, minimum 0.989). This is evidence of repeatability for this dataset and configuration, not proof of business validity.

## 5. Customer personas
Personas are generated from cluster means for age, income and spending score using the median age, income quartiles and the spending-score band cutoffs, giving low, mid and high levels for income and spending. Labels are descriptive and do not claim customer motivations. Each cluster should be reviewed using its numerical profile and size. Cluster numbers are arbitrary and are not ranks.

## 6. Supervised model evaluation
### Regression
The target is recorded spending score; input features are Age, Gender and Annual Income. The notebook compares a mean baseline, linear regression and a shallow decision tree using 5-fold cross-validation. The selected shallow tree recorded held-out MAE 13.37 and R² 0.148; the mean baseline held-out MAE was 18.67. The low R² indicates limited explanatory/predictive performance.

### Classification
The target is the manually defined spending-score band. A most-frequent baseline is compared with a shallow decision tree. Recorded test accuracy was 85% and macro F1 was 0.841. Since labels are derived from the spending score, this evaluates reproduction of chosen cutoffs, not future purchase prediction. Class-level performance differs, so accuracy alone is insufficient.

## 7. Business interpretation and experiments
Illustrative ideas may include testing loyalty benefits for a higher-spending cluster, premium assortment or service for a higher-income cluster, and low-cost engagement or discovery content for another cluster. These are hypotheses only. No campaign response, cost, margin or transaction data is available to validate them. Any rollout should be evaluated with a randomised holdout where feasible and measured on incremental outcomes and profitability.

### Discount payoff model
For each spending-score band, the expected payoff of an action is `p × payoff if the customer buys + (1 − p) × payoff if not`. The payoffs are +80 / 0 for No Discount and +50 / −10 for Discount. No Discount is better in both outcomes, so a discount pays only when it raises the purchase chance above a break-even point.

| Band | Assumed chance without / with discount | Expected payoff without / with | Break-even chance | Action |
|---|---|---|---|---|
| Low | 10% / 35% | 8 / 11 | 30% | Discount |
| Medium | 30% / 65% | 24 / 29 | 57% | Discount |
| High | 80% / 85% | 64 / 41 | Not reachable | No Discount |

The payoffs and chances are assumptions, chosen to illustrate the strategy rather than measured. This is an expected-payoff decision model inspired by game theory, not an equilibrium analysis.

## 8. Dashboard updates
A Discount strategy view lets the user change every payoff and purchase chance and see the recommended action, break-even point and total payoff for each policy.

The existing At a glance, Compare groups and Customer list views are retained. A K-means & personas view adds WCSS and silhouette comparisons, a cluster scatter plot, descriptive persona table, cluster profile chart and clearly caveated experiment ideas. Customer search, filters, sorting and CSV export remain available.

## 9. Limitations
The dataset is small and static. Clustering is sensitive to feature selection and scaling. Silhouette and ARI do not establish business usefulness. Model results come from a single train/test split and should be treated as exploratory. The analysis cannot infer causation, campaign lift, future purchase behaviour or customer lifetime value.

## 10. Conclusion
Grahak Gyaan is a useful academic and portfolio demonstration of data validation, exploratory analysis, supervised model evaluation, unsupervised clustering and dashboard development. Stronger business conclusions require larger representative data with transaction, time, campaign and financial outcomes.
