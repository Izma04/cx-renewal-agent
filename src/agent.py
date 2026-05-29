"""
Agent: LLM reasoning layer that selects the optimal intervention strategy.
The DECIDE stage — bridges the ML churn score with actionable outreach.
"""

import os
from dataclasses import dataclass
from enum import Enum
from anthropic import Anthropic
from dotenv import load_dotenv

from monitor import CustomerHealth

load_dotenv()


class InterventionType(str, Enum):
    DISCOUNT_OFFER = "discount_offer"
    CSM_OUTREACH = "csm_outreach"
    FEATURE_EDUCATION = "feature_education"
    EXEC_ESCALATION = "exec_escalation"
    NO_ACTION = "no_action"


@dataclass
class AgentDecision:
    """Structured output from the agent reasoning layer."""
    customer_id: str
    churn_risk: float
    intervention: InterventionType
    rationale: str
    urgency: str  # critical, high, medium, low
    confidence: float


DECISION_PROMPT = """You are a Customer Success AI agent. Your job is to analyze customer health signals and decide the best intervention to prevent churn.

## Customer Data
{customer_context}

## Churn Risk Score: {churn_risk:.2f} (0 = safe, 1 = will churn)

## Available Interventions
1. DISCOUNT_OFFER — Offer renewal discount. Best when price sensitivity is the primary driver.
2. CSM_OUTREACH — Schedule a CSM-led value review. Best when engagement is declining but relationship is salvageable.
3. FEATURE_EDUCATION — Send targeted feature adoption content. Best when low adoption suggests the customer isn't seeing full value.
4. EXEC_ESCALATION — Flag for executive sponsor outreach. Best for high-tier accounts with systemic issues.
5. NO_ACTION — Customer is healthy; no intervention needed.

## Rules
- Only intervene if churn_risk > 0.4
- EXEC_ESCALATION only for Enterprise tier with churn_risk > 0.8
- Consider tenure: long-tenured customers with sudden decline warrant more aggressive intervention
- Consider renewal timeline: customers within 30 days need immediate action

Respond in exactly this format:
INTERVENTION: [type]
URGENCY: [critical|high|medium|low]
CONFIDENCE: [0.0-1.0]
RATIONALE: [2-3 sentences explaining your reasoning]
"""


class RenewalAgent:
    """LLM-powered reasoning layer for intervention selection."""

    def __init__(self):
        self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    def decide(self, customer: CustomerHealth, churn_risk: float) -> AgentDecision:
        """Run the reasoning layer to select an intervention."""

        prompt = DECISION_PROMPT.format(
            customer_context=customer.to_context_string(),
            churn_risk=churn_risk,
        )

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )

        return self._parse_decision(customer.customer_id, churn_risk, response)

    def decide_batch(
        self, customers: list[tuple[CustomerHealth, float]]
    ) -> list[AgentDecision]:
        """Run decisions for multiple customers."""
        return [self.decide(c, risk) for c, risk in customers]

    def _parse_decision(
        self, customer_id: str, churn_risk: float, response
    ) -> AgentDecision:
        """Parse LLM response into structured decision."""
        text = response.content[0].text.strip()

        intervention = InterventionType.NO_ACTION
        urgency = "low"
        confidence = 0.5
        rationale = ""

        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("INTERVENTION:"):
                raw = line.split(":", 1)[1].strip().lower()
                try:
                    intervention = InterventionType(raw)
                except ValueError:
                    intervention = InterventionType.CSM_OUTREACH
            elif line.startswith("URGENCY:"):
                urgency = line.split(":", 1)[1].strip().lower()
            elif line.startswith("CONFIDENCE:"):
                try:
                    confidence = float(line.split(":", 1)[1].strip())
                except ValueError:
                    confidence = 0.5
            elif line.startswith("RATIONALE:"):
                rationale = line.split(":", 1)[1].strip()

        return AgentDecision(
            customer_id=customer_id,
            churn_risk=churn_risk,
            intervention=intervention,
            rationale=rationale,
            urgency=urgency,
            confidence=confidence,
        )
