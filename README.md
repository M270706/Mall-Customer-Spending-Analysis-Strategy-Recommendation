# Haqdaar (हक़दार): Who Should Get Which Coupon?

*Haqdaar* is Hindi for "the one who deserves it".

A shop has a limited number of coupons. This project predicts who will use each one, then works out the best way to share them. It uses real grocery shopping data and has an interactive Streamlit dashboard.

1. **Predict:** logistic regression estimates each household's chance of redeeming each campaign's coupons.
2. **Share:** linear programming decides which household gets which campaign when slots are limited.

## Results

**The prediction**, tested on 1,653 mailings from campaigns that ran after the training campaigns ended:

| Method | ROC AUC | Lift in top 20% |
|---|---:|---:|
| Logistic regression | 0.809 | 2.96× |
| Rank by past redemptions | 0.754 | 2.69× |
| Rank by recent spend | 0.644 | 1.49× |

**The plan**, for 1,161 households and three campaigns that overlapped in October 2017:

| Slots per campaign | Simple rule | Best plan | Gain |
|---:|---:|---:|---:|
| 50 | $390 | $444 | 13.7% |
| 100 | $548 | $592 | 7.9% |
| 200 | $752 | $767 | 2.0% |
| 300 | $879 | $881 | 0.2% |

The simple rule keeps taking the best single match that is still free. Planning everyone together helps most when coupons are scarce. These are **predicted** values and depend on the assumptions below.

**A check against history:** the store really mailed 157 of the pairs in the 100-slot plan, and 45% were redeemed. For the other mailed pairs it was 13%. The model predicted 56% for the plan's picks, so its dollar values are probably too high.

## Why the simple rule falls short

| | Campaign 1 | Campaign 2 |
|---|---:|---:|
| Household A | $5 | $4 |
| Household B | $4 | $1 |

With one coupon per campaign, the simple rule gives Campaign 1 to A because $5 is the biggest number. B is left with $1, for a total of $6. Giving Campaign 2 to A and Campaign 1 to B makes $8.

## The linear program

Let `x[i, j]` be 1 if household `i` gets campaign `j`.

```text
maximise    sum of value[i, j] * x[i, j]
subject to  each household gets at most one campaign
            each campaign gives out at most its number of slots
            0 <= x[i, j] <= 1

value = chance of redeeming * (extra profit - coupon cost) - mailing cost
```

This is a transportation problem, so the simplex method gives whole-number answers. The **shadow price** of a campaign is what one more slot is worth: with 100 slots each, $2.10 for campaign 18 and $0 for campaign 16.

**Assumptions:** $10 extra profit per redeeming household and $0.50 per mailing. The $3.85 coupon cost is a rough estimate from the data. All three can be changed in the dashboard.

## Data

[The Complete Journey](https://github.com/bradleyboehmke/completejourney) (84.51°) covers a year of shopping by 2,469 frequent-shopper households in 2017.

- `data/coupon_mailings.csv`: 5,296 household-campaign pairs from 18 campaigns, for training and testing.
- `data/campaign_choices.csv`: 1,161 households paired with each of the three October campaigns.

Features cover the 56 days before a campaign, plus earlier campaigns. To rebuild both files, follow the steps at the top of `scripts/prepare_complete_journey.py`.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/dashboard.py
```

Run the tests with `python -m unittest discover -s tests`.

## Project structure

```text
app/coupons.py        Step 1: the prediction model
app/allocation.py     Step 2: the linear program
app/dashboard.py      The dashboard (app/theme.py holds its styling)
notebooks/            The full analysis, step by step
scripts/              Rebuilds the data files
tests/                Automated tests
deliverables/         Updated report and the original coursework files
```

## Limitations

- Pairs that were never mailed cannot be checked, so this does not prove that the plan beats the simple rule in real life.
- Households were not mailed at random. Redeeming a coupon does not prove it caused extra sales; that needs a randomised control group.
- The data covers frequent shoppers at one grocery chain for one year.

## Credits

- Original project, Grahak Gyaan (Semester IV, 2025–26): Mehi Manswa Bhagat and Dipanshu Yadav. It used the Mall Customers dataset, and the Word, PDF and PowerPoint files in `deliverables/` describe that version.
- The Complete Journey: 84.51°, from the `completejourney` R package by Brad Boehmke and Steven M. Mortimer (CC0). Summarised to household and campaign level here.
