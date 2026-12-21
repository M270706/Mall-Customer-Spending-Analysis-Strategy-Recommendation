"""Small prediction API. Run from the project root: uvicorn api.main:app --reload"""
from functools import lru_cache
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.policy import DEFAULT_COST, DEFAULT_MARGIN
from src.predict import load_engine

app = FastAPI(title="Grahak Gyaan campaign engine")
get_engine = lru_cache(maxsize=1)(load_engine)


class Customer(BaseModel):
    recency: int = Field(ge=1, le=12, description="Months since last purchase")
    history: float = Field(ge=0, allow_inf_nan=False, description="Spend in the past year ($)")
    mens: Literal[0, 1]
    womens: Literal[0, 1]
    newbie: Literal[0, 1]
    zip_code: Literal["Rural", "Suburban", "Urban"]
    channel: Literal["Multichannel", "Phone", "Web"]


class ScoreRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)
    margin: float = Field(DEFAULT_MARGIN, ge=0, le=1)
    cost: float = Field(DEFAULT_COST, ge=0, allow_inf_nan=False)


@app.get("/health")
def health():
    return {"status": "ok", "model": get_engine().model_name}


@app.post("/score")
def score(request: ScoreRequest):
    customers = pd.DataFrame([c.model_dump() for c in request.customers])
    result = get_engine().score(customers, request.margin, request.cost)
    columns = ["customer_segment", "mens_uplift", "womens_uplift", "recommended_campaign", "expected_profit"]
    return {"results": result[columns].to_dict("records")}
