# Haqdaar: Project Report

## 1. The problem
Shops send coupons to a lot of people who never use them. If there are only 100 coupons for a campaign, it matters who gets them. It gets harder when several campaigns run at once and each household should get only one.

## 2. Why the data changed
The first version used the Mall Customers dataset. It has 200 customers and a ready-made spending score, but no purchases. Whatever we find in it, there is no way to check it.

The Complete Journey (84.51°) has a year of real grocery shopping by 2,469 households, along with the coupons they were sent and the ones they used. This project uses 5,296 household and campaign pairs from 18 campaigns. Campaigns that ran past December 2017 were left out, because we cannot see how they ended.

## 3. Predicting who will use a coupon
Logistic regression was used because the answer is yes or no and the weights are easy to read. The inputs are spend, trips, discounts and purchases of the couponed products in the 56 days before a campaign, plus earlier campaigns and coupons used.

Older campaigns were used for training and later ones for testing. Random forest and gradient boosting were also tried on the validation campaign, but they did worse (ROC AUC 0.756 and 0.749, against 0.785).

On 1,653 later mailings, logistic regression scored 0.809. Simply ranking households by past coupon use gave 0.754. The most useful input was recent spend on the couponed products, followed by coupons used before.

## 4. Sharing the coupons
Each pair of household and campaign gets a value: `chance × (extra profit − coupon cost) − mailing cost`. The linear program finds the plan with the highest total. Each household gets at most one campaign, and no campaign goes over its slots. It is a transportation problem, solved with the simplex method.

With 100 slots in each of three campaigns, the best plan is worth a predicted $592. Picking the best free pair each time gives $548, so planning adds 7.9%. With 50 slots the gain is 13.7%, and with 300 it almost disappears. Planning matters most when coupons are scarce.

One more slot would be worth about $2.10 in campaign 18 and nothing in campaign 16.

## 5. Checking it against what happened
The store had really mailed 157 of the plan's pairs. 45% of them used a coupon, against 13% of the other mailed pairs. That is a good sign, but the model had expected 56%, so its dollar values are probably too high.

## 6. What this does not show
- The extra profit ($10) and mailing cost ($0.50) are assumptions, and the coupon cost ($3.85) is a rough estimate.
- Pairs that were never mailed cannot be checked, so the gain over the simple rule is a prediction.
- Using a coupon does not prove that it caused the sale.
- One grocery chain, one year, and regular shoppers only.

## 7. What to do next
Run a real campaign where some households are picked by the plan and others at random, then compare the two.
