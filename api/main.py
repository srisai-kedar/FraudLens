import sys, os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from contextlib import asynccontextmanager
from typing import Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.explain import explain_account, load_artifacts


ARTIFACTS = {}


class AccountRequest(BaseModel):
    account_id: str
    features: Dict[str, float]


class Contributor(BaseModel):
    feature: str
    impact: float


class ScoreResponse(BaseModel):
    account_id: str
    risk_score: float
    risk_tier: str
    top_contributors: List[Contributor]
    rationale: str


class BatchRequest(BaseModel):
    accounts: List[AccountRequest]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    model, explainer, feature_cols, threshold = load_artifacts()
    ARTIFACTS.update(
        {
            "model": model,
            "explainer": explainer,
            "feature_cols": feature_cols,
            "threshold": threshold,
        }
    )
    yield
    ARTIFACTS.clear()


app = FastAPI(title="FraudLens Scoring API", version="0.1.0", lifespan=lifespan)


def _validate_and_score(req: AccountRequest) -> ScoreResponse:
    if "model" not in ARTIFACTS:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")

    feature_cols = ARTIFACTS["feature_cols"]
    missing_columns = [column for column in feature_cols if column not in req.features]
    if missing_columns:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required feature columns: {', '.join(missing_columns)}",
        )

    row = pd.Series({"account_id": req.account_id, **req.features})
    explanation = explain_account(
        row,
        ARTIFACTS["model"],
        ARTIFACTS["explainer"],
        feature_cols,
    )

    contributors = [
        Contributor(feature=feature, impact=round(float(impact), 4))
        for feature, impact in explanation["top_contributors"]
    ]
    return ScoreResponse(
        account_id=str(explanation["account_id"]),
        risk_score=float(explanation["risk_score"]),
        risk_tier=str(explanation["risk_tier"]),
        top_contributors=contributors,
        rationale=str(explanation["rationale"]),
    )


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in ARTIFACTS}


@app.post("/score", response_model=ScoreResponse)
def score(req: AccountRequest):
    return _validate_and_score(req)


@app.post("/score/batch", response_model=List[ScoreResponse])
def score_batch(req: BatchRequest):
    if len(req.accounts) > 1000:
        raise HTTPException(status_code=413, detail="Batch size exceeds 1000 accounts.")
    return [_validate_and_score(account) for account in req.accounts]
