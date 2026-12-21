# Grahak Gyaan: Campaign Decision Engine

Most models predict **who will buy**. This one estimates **who visits because of the campaign**, then recommends an e-mail only when the expected profit covers its cost.

![Dashboard](docs/dashboard.png)

## Results
Based on a randomised test of 64,000 customers. Model results come from a 30% held-out test set.

| Question | Finding |
|---|---|
| Did the e-mails work? | Yes. Visits rose by **7.7 points** (men's) and **4.5 points** (women's), from 10.6% |
| Can the women's e-mail be targeted? | Yes. Contacting the best-scored half captured **80%** of the extra visits (95% interval: 68% to 97%) |
| Is the uplift model better than an ordinary response model? | Not proven. It scored higher for the women's e-mail and lower for the men's, but the intervals overlap |
| Can the men's e-mail be targeted? | No clear evidence. It works across all customer groups |
| Does the full engine earn more than sending the men's e-mail to everyone? | **No.** At a 30% margin and $0.10 cost it earned $73 less per 1,000 customers (95% interval: $3 to $156 less) |

**What this means:** send the men's e-mail widely. Use the uplift ranking when only the women's campaign is available or when you can contact a limited number of people. The margin and cost are assumptions, not measured values.

## How it works
```mermaid
flowchart LR
    A[Campaign data] --> B[Validation]
    B --> C[Uplift models<br/>XGBoost]
    B --> D[Segments<br/>K-means]
    C --> E[Expected profit]
    E --> F[Recommended campaign]
    C --> G[SHAP explanation]
    F --> H[Dashboard and API]
    G --> H
    D --> H
    H --> I[Draft message<br/>LLM or template]
```

`Expected profit = uplift × value of a visit × margin − campaign cost`

| Part | What it does |
|---|---|
| `src/data.py` | Loads, checks and encodes customer data |
| `src/uplift.py` | T-learner and X-learner, written out in full |
| `src/evaluation.py` | Qini curve and policy evaluation |
| `src/policy.py` | Profit formula and campaign choice |
| `src/segmentation.py` | K-means compared with a Gaussian Mixture |
| `src/train.py` | Trains everything and writes `reports/metrics.json` |
| `src/predict.py` | Scores customers and explains results with SHAP |
| `src/messages.py` | Drafts a message; the LLM never makes the decision |
| `app/dashboard.py` | Streamlit dashboard |
| `api/main.py` | FastAPI prediction service |
| `notebooks/` | Analysis with charts and reasoning |
| `v1_mall_customers/` | The original project, unchanged |

## Run it
Needs Python 3.12 or 3.13. On a Mac, XGBoost also needs `brew install libomp`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app/dashboard.py
```

| Task | Command |
|---|---|
| Retrain and rebuild the metrics | `python -m src.train` |
| Run the tests | `python -m pytest` |
| Start the API (docs at `/docs`) | `uvicorn api.main:app --reload` |
| Run in Docker | `docker build -t grahak-gyaan . && docker run -p 8501:8501 grahak-gyaan` |

**Optional LLM messages:** set `LLM_API_KEY`, `LLM_MODEL` and `LLM_BASE_URL` for any service with an OpenAI-compatible endpoint. Without them, the app uses a template.

## Method
- **Split:** 70% train, 30% test, balanced by campaign group and visits.
- **Model choice:** 5-fold cross-validation on training data. The X-learner and logistic T-learner were almost tied.
- **Uncertainty:** 1,000 bootstrap samples for test results.
- **Policy test:** uses real spend from customers whose random campaign matched the recommendation.

## Limits
- The campaign ran in 2008 for one US retailer, so the effects may not carry over.
- It tested e-mails, not discounts, and tracked results for two weeks.
- Purchases are rare (0.9%), so the models predict visits and profit estimates are noisy.
- Every extra visit is given the same average value, which is a simplification.
- A new A/B test is needed before real use.

## Credits
- **Original project (v1):** Mehi Manswa Bhagat and Dipanshu Yadav, [Mall Customer Spending Analysis](https://github.com/M270706/Mall-Customer-Spending-Analysis-Strategy-Recommendation). In v1, the payoff values appear only in the report and slides, not in the code.
- **Campaign engine upgrade (v2):** Vishwesh Shukla
- **Data:** Kevin Hillstrom, [MineThatData E-Mail Analytics Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html), 2008
