"""
Email Generator: Claude API drafts personalized renewal outreach.
The ACT stage — generates context-aware emails queued for CSM review.
"""

import os
from dataclasses import dataclass
from datetime import datetime
from anthropic import Anthropic
from dotenv import load_dotenv

from monitor import CustomerHealth
from agent import AgentDecision, InterventionType

load_dotenv()


@dataclass
class GeneratedEmail:
    """Email draft queued for CSM review."""
    customer_id: str
    subject: str
    body: str
    intervention_type: str
    generated_at: str
    status: str = "pending_review"


EMAIL_PROMPT = """You are writing a customer success email for a B2B SaaS company. The email must feel personal, empathetic, and action-oriented — never generic or pushy.

## Customer Context
{customer_context}

## Agent Decision
Intervention: {intervention}
Rationale: {rationale}

## Email Guidelines by Intervention Type

**discount_offer**: Lead with value delivered, mention upcoming renewal naturally, offer to discuss flexible terms. Never open with the discount.

**csm_outreach**: Acknowledge the customer's situation without being alarmist. Offer a specific time commitment (e.g., "20-minute call"). Focus on understanding their needs, not selling.

**feature_education**: Highlight 2-3 specific features relevant to their industry/use case that they haven't adopted. Include a concrete benefit for each.

**exec_escalation**: Executive tone — brief, strategic, focused on partnership. Acknowledge the account's importance and propose a strategic review.

## Format
Respond with exactly:
SUBJECT: [subject line]
BODY: [email body]

Keep the email under 150 words. Use [Name], [Product], and [Company] as placeholders.
"""


class EmailGenerator:
    """Generate personalized outreach emails using Claude API."""

    def __init__(self):
        self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.queue: list[GeneratedEmail] = []

    def generate(
        self, customer: CustomerHealth, decision: AgentDecision
    ) -> GeneratedEmail:
        """Draft a personalized email based on the agent's decision."""

        if decision.intervention == InterventionType.NO_ACTION:
            return GeneratedEmail(
                customer_id=customer.customer_id,
                subject="",
                body="No action required — customer is healthy.",
                intervention_type="no_action",
                generated_at=datetime.now().isoformat(),
                status="skipped",
            )

        prompt = EMAIL_PROMPT.format(
            customer_context=customer.to_context_string(),
            intervention=decision.intervention.value,
            rationale=decision.rationale,
        )

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )

        email = self._parse_email(customer.customer_id, decision, response)
        self.queue.append(email)
        return email

    def get_queue(self) -> list[GeneratedEmail]:
        """Return all pending emails for CSM review."""
        return [e for e in self.queue if e.status == "pending_review"]

    def approve(self, customer_id: str) -> bool:
        """Mark an email as approved (would integrate with email service)."""
        for email in self.queue:
            if email.customer_id == customer_id and email.status == "pending_review":
                email.status = "approved"
                return True
        return False

    def _parse_email(
        self, customer_id: str, decision: AgentDecision, response
    ) -> GeneratedEmail:
        """Parse LLM response into structured email."""
        text = response.content[0].text.strip()

        subject = ""
        body = ""

        if "SUBJECT:" in text and "BODY:" in text:
            parts = text.split("BODY:", 1)
            subject = parts[0].replace("SUBJECT:", "").strip()
            body = parts[1].strip()
        else:
            body = text

        return GeneratedEmail(
            customer_id=customer_id,
            subject=subject,
            body=body,
            intervention_type=decision.intervention.value,
            generated_at=datetime.now().isoformat(),
        )
