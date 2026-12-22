# Grahak Gyaan: Updated Project Report

## 1. Summary
The first version of this project used the 200-row Mall Customers dataset. This version replaces it with real purchases: a year of grocery shopping and coupon campaigns from The Complete Journey (84.51°). The main finding is that past behaviour predicts coupon use far better than demographics predict spend.

## 2. Data
The source covers 2,469 frequent-shopper households in 2017. Two tables were built from about 1.47 million purchase lines:

- 801 households with known age and income, with their spend, trips, basket size, discounts and coupon use.
- 5,296 household-campaign pairs from 18 campaigns, with shopping in the 56 days before each campaign.

Purchase times were converted from UTC to US Eastern time so that they line up with campaign dates. Campaigns that ran past December 2017 were left out because their redemptions are incomplete.

## 3. Demographics and spend
Age, income, household size and children were used to predict annual spend with 5-fold cross-validation. The best model, ridge regression, reached R² of about 0.03. Demographics alone are a poor guide to customer value.

## 4. K-means groups
Households were grouped by trips, basket size and discount share. Three groups had the best silhouette score, 0.279. Refits agreed, but the low score means that the groups overlap and should be read as a summary.

## 5. Coupon redemption model
The model predicts whether a household redeems a coupon from a campaign it was mailed. Training campaigns always end before the held-out ones start. Logistic regression was chosen on an August to September campaign, then scored on 1,653 mailings from October to December.

| Method | ROC AUC | PR AUC | Lift in top 20% |
|---|---:|---:|---:|
| Logistic regression | 0.809 | 0.533 | 2.96× |
| Rank by past redemptions | 0.754 | 0.418 | 2.69× |
| Rank by recent spend | 0.644 | 0.230 | 1.49× |

The strongest signals are recent spend on the couponed products and earlier redemptions. The highest scores are too confident, so the model works better as a ranking than as an exact chance.

## 6. Coupon strategy
A mailing pays off when `redemption rate × (extra profit − coupon cost)` is more than the mailing cost. Assuming a $0.50 mailing and $10 extra profit, with an estimated $3.85 coupon cost, break-even is 8.1%. On the test campaigns, mailing only households above break-even in the model would have been worth $954, against $809 for mailing everyone. These values change with the assumptions.

This replaces the first version's payoff matrix. In that matrix, No Discount paid more whether or not the customer bought, so it could not support discounts for any group.

## 7. Repeat purchases
A separate model uses UCI Online Retail orders to predict who will order again within 90 days. It reached ROC AUC 0.743, against 0.713 for ranking by spend. See the README for details.

## 8. Limitations
- Households were not mailed at random. A redemption does not prove that the coupon caused extra sales.
- The data covers frequent shoppers at one chain for one year.
- Mailing cost and extra profit are assumptions.

## 9. Next step
Run or find a campaign with a randomised control group to measure the extra sales that coupons cause.
