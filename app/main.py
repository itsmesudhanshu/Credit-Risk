import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.woe import apply_woe

artifact = joblib.load(ROOT / "models" / "scorecard.joblib")
app = FastAPI(title="Credit Risk Scorecard API")


class Applicant(BaseModel):
    features: dict


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score(applicant: Applicant):
    values = {c: applicant.features.get(c, np.nan) for c in artifact["features"]}
    row = pd.DataFrame([values])

    X = pd.DataFrame({c: apply_woe(row, c, artifact["woe_maps"][c]) for c in artifact["features"]})
    pd_value = float(artifact["model"].predict_proba(X)[:, 1][0])

    points = artifact["offset"] + artifact["factor"] * np.log((1 - pd_value) / pd_value)
    decision = "approve" if points >= artifact["cutoff"] else "refer"

    return {"pd": round(pd_value, 4), "score": round(float(points), 1), "decision": decision}