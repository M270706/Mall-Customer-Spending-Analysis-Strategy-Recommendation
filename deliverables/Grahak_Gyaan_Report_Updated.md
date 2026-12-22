# Grahak Gyaan: Updated Project Report

## 1. Question
A shop has several coupon campaigns and a limited number of slots in each. Which household should get which campaign?

## 2. Data
The Complete Journey (84.51°) covers a year of grocery shopping by 2,469 frequent-shopper households in 2017. The model uses 5,296 household-campaign pairs from 18 campaigns. Campaigns that ran past December 2017 were left out because their redemptions are incomplete.

## 3. Step 1: prediction
Logistic regression predicts whether a household redeems a coupon. Its inputs are spend, trips, discounts and purchases of the couponed products in the 56 days before a campaign, plus earlier campaigns and redemptions.

Training campaigns always end before the held-out ones start. Logistic regression beat random forest and gradient boosting on validation data (ROC AUC 0.785, 0.756 and 0.749). On 1,653 later mailings it reached 0.809, against 0.754 for ranking by past redemptions.

## 4. Step 2: allocation
The expected value of a mailing is `chance × (extra profit − coupon cost) − mailing cost`. A linear program picks the plan with the highest total value, where each household gets at most one campaign and each campaign has a slot limit. It is a transportation problem solved with the simplex method.

With 100 slots in each of three campaigns, the best plan has a predicted value of $592, against $548 for a rule that keeps taking the best single match. The gain is 7.9%. It rises to 13.7% with 50 slots and almost disappears with 300, because there is little to decide when coupons are plentiful.

The shadow prices show where to add slots: one more is worth about $2.10 in campaign 18 and nothing in campaign 16.

## 5. Check against history
The store really mailed 157 of the plan's pairs. Of these, 45% were redeemed, against 13% of the other mailed pairs. The model had predicted 56%, so the dollar values are probably too high.

## 6. Limitations
- The $10 extra profit and $0.50 mailing cost are assumptions, and the $3.85 coupon cost is a rough estimate.
- Pairs that were never mailed cannot be checked, so the gain over the simple rule is predicted, not proven.
- Households were not mailed at random, so a redemption does not prove that the coupon caused extra sales.
- The data covers one chain, one year and frequent shoppers only.

## 7. Next step
Test the plan in a campaign with a randomised control group.
