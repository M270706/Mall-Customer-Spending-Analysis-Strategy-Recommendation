import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src import messages
from src.data import ARMS, CAMPAIGNS, CONTROL, FEATURES, encode, load_campaign_data, validate_features
from src.evaluation import policy_value, qini_score
from src.policy import expected_profit, recommend
from src.predict import load_engine
from src.uplift import TLearner, XLearner, logistic


@pytest.fixture(scope="module")
def data():
    return load_campaign_data()


@pytest.fixture(scope="module")
def engine():
    return load_engine()


def customer(**changes):
    row = dict(recency=6, history=240.0, mens=1, womens=0, newbie=0, zip_code="Urban", channel="Web")
    return pd.DataFrame([{**row, **changes}])


# Data
def test_dataset_is_complete_and_groups_are_similar_in_size(data):
    assert len(data) == 64_000
    assert set(data["segment"]) == set(ARMS)
    assert data["segment"].value_counts(normalize=True).between(0.33, 0.34).all()


def test_source_spelling_is_corrected():
    assert validate_features(customer(zip_code=" Surburban "))["zip_code"].iloc[0] == "Suburban"


@pytest.mark.parametrize("changes", [
    {"recency": 0}, {"recency": "soon"}, {"recency": None}, {"history": -1}, {"history": np.inf},
    {"mens": 2}, {"womens": 0.5}, {"zip_code": "Moon"}, {"channel": None},
])
def test_bad_values_are_rejected(changes):
    with pytest.raises(ValueError, match="Please check"):
        validate_features(customer(**changes))


def test_missing_columns_and_empty_files_are_rejected():
    with pytest.raises(ValueError, match="missing these columns: channel"):
        validate_features(customer().drop(columns="channel"))
    with pytest.raises(ValueError, match="empty"):
        validate_features(customer().iloc[0:0])


def test_outcomes_are_never_used_as_model_inputs(data):
    assert not {"visit", "conversion", "spend", "segment"} & set(encode(data.head()).columns)


# Uplift models, checked on simulated data where the true effect is known
@pytest.mark.parametrize("model", [TLearner(logistic), XLearner()])
def test_models_find_the_customers_who_respond(model):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"responds": rng.integers(0, 2, 8000), "noise": rng.normal(size=8000)}).astype(float)
    treated = rng.integers(0, 2, 8000)
    y = rng.binomial(1, 0.1 + 0.3 * treated * X["responds"].to_numpy())
    uplift = model.fit(X, treated, y).predict(X)
    responders = X["responds"].to_numpy() == 1
    assert uplift[responders].mean() == pytest.approx(0.3, abs=0.06)
    assert uplift[~responders].mean() == pytest.approx(0.0, abs=0.06)


def test_qini_rewards_a_correct_ranking():
    rng = np.random.default_rng(1)
    responds, treated = rng.integers(0, 2, 20_000), rng.integers(0, 2, 20_000)
    y = rng.binomial(1, 0.1 + 0.3 * treated * responds)
    good, wrong = qini_score(responds, treated, y), qini_score(-responds, treated, y)
    chance = qini_score(rng.random(20_000), treated, y)
    assert good > 20 and wrong < -20 and abs(chance) < 10


# Decisions
def test_profit_formula_and_choice():
    uplift = pd.DataFrame({"Mens E-Mail": [0.10, 0.01], "Womens E-Mail": [0.05, 0.02]})
    profit = expected_profit(uplift, value_per_visit=10, margin=0.5, cost=0.2)
    assert profit.iloc[0].tolist() == pytest.approx([0.30, 0.05])
    plan = recommend(uplift, 10, 0.5, 0.2)
    assert plan["recommended_campaign"].tolist() == ["Mens E-Mail", CONTROL]
    assert plan["expected_profit"].tolist() == pytest.approx([0.30, 0.0])


def test_invalid_assumptions_are_rejected():
    uplift = pd.DataFrame({"Mens E-Mail": [0.1], "Womens E-Mail": [0.1]})
    with pytest.raises(ValueError):
        expected_profit(uplift, 10, margin=1.5)
    with pytest.raises(ValueError):
        expected_profit(uplift, 10, cost=-1)


def test_policy_value_uses_only_matching_customers():
    segment = np.array(["Mens E-Mail", CONTROL, "Mens E-Mail", CONTROL])
    choice = np.array(["Mens E-Mail", "Mens E-Mail", CONTROL, CONTROL])
    assert policy_value(choice, segment, [1.0, 99.0, 99.0, 0.0]) == pytest.approx(0.5)


# Trained engine
def test_engine_scores_and_higher_cost_contacts_fewer(engine, data):
    sample = data.sample(500, random_state=0)[list(FEATURES)]
    cheap, costly = engine.score(sample, cost=0.0), engine.score(sample, cost=5.0)
    assert (cheap["recommended_campaign"] != CONTROL).sum() > 0
    assert (costly["recommended_campaign"] == CONTROL).all()
    assert cheap.index.equals(sample.index)


def test_explanation_adds_up_to_the_prediction(engine):
    row = customer()
    for arm in CAMPAIGNS:
        effects, base = engine.explain(row, arm)
        assert base + effects.iloc[0].sum() == pytest.approx(engine.uplift(row)[arm].iloc[0], abs=1e-5)


# API and messages
def test_api():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    good = client.post("/score", json={"customers": customer().to_dict("records")})
    assert good.status_code == 200 and good.json()["results"][0]["recommended_campaign"] in ARMS
    bad = client.post("/score", json={"customers": customer(recency=99).to_dict("records")})
    assert bad.status_code == 422


def test_message_uses_template_without_a_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    text, source = messages.write_message("Mens E-Mail", "Lapsed, high spend")
    assert source == "template" and "men's collection" in text


def test_message_falls_back_when_the_service_fails(monkeypatch):
    for name, value in (("LLM_API_KEY", "x"), ("LLM_MODEL", "m"), ("LLM_BASE_URL", "https://example.invalid")):
        monkeypatch.setenv(name, value)

    def fail(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(messages.urllib.request, "urlopen", fail)
    assert messages.write_message("Womens E-Mail", "Recent, low spend")[1] == "template"
