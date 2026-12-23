# Haqdaar (हक़दार): Who Should Get Which Coupon?

*Haqdaar* is Hindi for "the one who deserves it".

**[Try the live dashboard](https://haqdaar-coupon-allocation-dkmfh6vtwe5djlepwomacr.streamlit.app/)** · [Report](docs/Haqdaar_Report.pdf) · [Slides](docs/Haqdaar_Slides.pptx)

If the app has gone to sleep, wake it up and give it a minute to load.

A shop has only so many coupons to give out. Send them to people who never use them and they are wasted. So who should get which one?

This project answers that in two steps. Logistic regression estimates how likely each household is to use a coupon. Linear programming then shares the coupons out, given that there are not enough for everyone.

## How the project got here

It began as a segmentation project on the Mall Customers dataset, which has 200 rows and no purchase history. You can draw clusters on it, but you cannot check whether they mean anything, because it never says what a customer did next.

So the data was replaced with a year of real grocery shopping that includes coupon campaigns. For a while the project did too much: clustering, repeat purchases and coupon strategy all at once. It is now cut down to one question, which is easier to test and easier to explain.

## Step 1: Who will use a coupon?

The model looks at the 56 days before a campaign: how much a household spent, how often it came, and whether it already buys the products on the coupon. It also knows how many coupons the household used earlier.

The model is trained on older campaigns and tested on later ones. A random split would have let it learn from the future.

| Method | ROC AUC | Lift in top 20% |
|---|---:|---:|
| Logistic regression | 0.809 | 2.96× |
| Rank by past redemptions | 0.754 | 2.69× |
| Rank by recent spend | 0.644 | 1.49× |

Big spenders are not always coupon users. Ranking by spend alone did worst.

## Step 2: Who gets which one?

The obvious method is to keep picking the best household and coupon pair that is still free. This small example shows where it goes wrong:

| | Campaign 1 | Campaign 2 |
|---|---:|---:|
| Household A | $5 | $4 |
| Household B | $4 | $1 |

There is one coupon in each campaign. The obvious method gives Campaign 1 to A, since $5 is the biggest number, and B is left with $1. Total: $6. Swap them and the total is $8.

Linear programming looks at everyone together, so it finds the swap:

```text
maximise    sum of value[i, j] * x[i, j]
subject to  each household gets at most one campaign
            each campaign gives out at most its number of slots
            0 <= x[i, j] <= 1

value = chance of using it * (extra profit - coupon cost) - mailing cost
```

This is a transportation problem, so the simplex method gives whole-number answers and never splits a coupon.

Here is the result for 1,161 households and three campaigns from October 2017:

| Slots per campaign | Simple rule | Best plan | Gain |
|---:|---:|---:|---:|
| 50 | $390 | $444 | 13.7% |
| 100 | $548 | $592 | 7.9% |
| 200 | $752 | $767 | 2.0% |
| 300 | $879 | $881 | 0.2% |

The fewer the coupons, the more planning helps. With 300 slots there is hardly anything to decide.

The shadow prices show where to add coupons. At 100 slots each, one more is worth about $2.10 in campaign 18 and nothing in campaign 16.

## Does it hold up?

Partly. The store had really mailed 157 of the pairs in the 100-slot plan, and 45% of them used a coupon. For the other mailed pairs it was 13%.

The model expected 56%, though, so it is too confident and the dollar values above are probably too high.

Other things to keep in mind:

- The $10 extra profit and $0.50 mailing cost are assumptions, because the data has neither. The $3.85 coupon cost is a rough estimate. All three can be changed in the dashboard.
- Pairs that were never mailed cannot be checked. The gain over the simple rule is predicted, not proven.
- Someone who used a coupon might have bought the product anyway. Only a randomised test could tell.
- The data covers regular shoppers at one grocery chain for one year.

## Data

[The Complete Journey](https://github.com/bradleyboehmke/completejourney) (84.51°) follows 2,469 households through 2017.

- `data/coupon_mailings.csv`: 5,296 household and campaign pairs from 18 campaigns, used for training and testing.
- `data/campaign_choices.csv`: 1,161 households paired with each of the three October campaigns.

To rebuild both files, follow the steps at the top of `scripts/prepare_complete_journey.py`.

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
app/
  coupons.py          Step 1: the prediction model
  allocation.py       Step 2: the linear program
  dashboard.py        The Streamlit dashboard
  theme.py            Its colours and styling
data/                 The two data files the project uses
docs/                 Report (Word and PDF) and interactive slides
  original/           The report from the first version, Grahak Gyaan
notebooks/            The full analysis, step by step
scripts/              Rebuilds the data files
tests/                Automated tests
```

## Credits

- Original project, Grahak Gyaan (Semester IV, 2025–26): Mehi Manswa Bhagat and Dipanshu Yadav. It used the Mall Customers dataset, and its report is in `docs/original/`. The original slides and Word report are saved under the `v1-full` tag.
- The Complete Journey: 84.51°, from the `completejourney` R package by Brad Boehmke and Steven M. Mortimer (CC0). Summarised to household and campaign level here.
