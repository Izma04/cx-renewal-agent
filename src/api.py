"""
FastAPI service: RESTful endpoints for the CX Renewal Agent pipeline.
Exposes prediction, outreach generation, and review queue endpoints.
"""

import sys
import os

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from monitor import HealthMonitor
from churn_model import ChurnPredictor
from agent import RenewalAgent
from email_generator import EmailGenerator

app = FastAPI(
    title="CX Renewal Agent API",
    description="Agentic AI for Customer Success — predict churn, decide interventions, generate outreach.",
    version="1.0.0",
)

# Initialize components
monitor = HealthMonitor()
predictor = ChurnPredictor()
agent = RenewalAgent()
email_gen = EmailGenerator()


class PredictRequest(BaseModel):
    customer_id: str


class PredictResponse(BaseModel):
    customer_id: str
    churn_risk: float
    risk_level: str


class OutreachResponse(BaseModel):
    customer_id: str
    churn_risk: float
    intervention: str
    urgency: str
    rationale: str
    email_subject: str
    email_body: str
    status: str


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "cx-renewal-agent"}


@app.post("/predict", response_model=PredictResponse)
def predict_churn(req: PredictRequest):
    """Score churn risk for a single customer."""
    features = monitor.get_features_for_model(req.customer_id)
    if features is None:
        raise HTTPException(status_code=404, detail=f"Customer {req.customer_id} not found")

    risk = predictor.predict_risk(features)
    level = "critical" if risk > 0.8 else "high" if risk > 0.6 else "medium" if risk > 0.4 else "low"

    return PredictResponse(
        customer_id=req.customer_id,
        churn_risk=round(risk, 4),
        risk_level=level,
    )


@app.post("/generate-outreach", response_model=OutreachResponse)
def generate_outreach(req: PredictRequest):
    """Full agent loop: predict → decide → draft email."""
    customer = monitor.get_customer(req.customer_id)
    if customer is None:
        raise HTTPException(status_code=404, detail=f"Customer {req.customer_id} not found")

    features = monitor.get_features_for_model(req.customer_id)
    risk = predictor.predict_risk(features)

    decision = agent.decide(customer, risk)
    email = email_gen.generate(customer, decision)

    return OutreachResponse(
        customer_id=req.customer_id,
        churn_risk=round(risk, 4),
        intervention=decision.intervention.value,
        urgency=decision.urgency,
        rationale=decision.rationale,
        email_subject=email.subject,
        email_body=email.body,
        status=email.status,
    )


@app.get("/queue")
def get_review_queue():
    """Return all pending outreach emails for CSM review."""
    pending = email_gen.get_queue()
    return {
        "total_pending": len(pending),
        "emails": [
            {
                "customer_id": e.customer_id,
                "subject": e.subject,
                "intervention": e.intervention_type,
                "generated_at": e.generated_at,
                "status": e.status,
            }
            for e in pending
        ],
    }
