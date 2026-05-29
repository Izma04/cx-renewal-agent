# CX Renewal Agent — Agentic AI for Customer Success

An autonomous AI agent that monitors customer health signals, predicts churn risk, and auto-generates personalized renewal outreach — replacing reactive retention workflows with proactive, AI-driven customer success.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## Why This Exists

Enterprise customer success teams react to churn *after* signals are already critical — a missed renewal, a drop in usage, a spike in support tickets. By then, the customer is halfway out the door.

**CX Renewal Agent** flips this: it continuously monitors health signals, autonomously decides which intervention to trigger, and drafts personalized outreach — all before a human CSM even opens their dashboard.

This isn't a chatbot. It's an **agentic system** — it observes, reasons, and acts.

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   CX Renewal Agent                  │
├─────────────┬─────────────────┬─────────────────────┤
│   MONITOR   │     DECIDE      │        ACT          │
│             │                 │                     │
│ Ingest:     │ XGBoost model   │ Claude API drafts   │
│ • Usage     │ scores churn    │ personalized        │
│   frequency │ probability     │ renewal email       │
│ • Support   │                 │                     │
│   tickets   │ LLM reasoning   │ Routes to CSM       │
│ • NPS score │ selects best    │ review queue via    │
│ • Contract  │ intervention:   │ FastAPI endpoint    │
│   date      │ • Discount      │                     │
│ • Feature   │ • CSM outreach  │ Logs action +       │
│   adoption  │ • Feature edu   │ rationale for       │
│             │ • Exec escalate │ audit trail         │
└─────────────┴─────────────────┴─────────────────────┘
         ▲                              │
         │         Streamlit UI         │
         └──────── (Dashboard) ─────────┘
```

---

## The Agent Loop (What Makes It "Agentic")

| Step | Component | What It Does |
|------|-----------|--------------|
| **Monitor** | `src/monitor.py` | Ingests customer health dataset — usage frequency, support ticket count, NPS, contract renewal date, feature adoption rate |
| **Decide** | `src/churn_model.py` + `src/agent.py` | XGBoost scores churn probability (0–1). If risk > threshold, the LLM reasoning layer evaluates customer context and selects the optimal intervention strategy |
| **Act** | `src/email_generator.py` | Claude API generates a personalized renewal email using the customer's usage patterns, pain points, and account history. Email is queued for CSM review — never sent unsupervised |

A chatbot answers questions when asked. This agent **takes autonomous action** based on continuous monitoring — that's the distinction.

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Data & ML | Python, pandas, XGBoost | Customer health scoring & churn prediction |
| Agent Logic | Claude API (Anthropic) | Contextual reasoning + intervention selection |
| Email Generation | Claude API | Personalized renewal outreach drafting |
| API | FastAPI | RESTful endpoints for predictions & email queue |
| Dashboard | Streamlit | Visual monitoring of customer health & agent actions |
| Data | Synthetic CX dataset | Simulates enterprise customer health signals |

---

## Quick Start

### Prerequisites
- Python 3.10+
- Anthropic API key ([get one here](https://console.anthropic.com/))

### Installation

```bash
git clone https://github.com/Izma04/cx-renewal-agent.git
cd cx-renewal-agent
pip install -r requirements.txt
```

### Set up environment

```bash
cp .env.example .env
# Add your ANTHROPIC_API_KEY to .env
```

### Run the pipeline

```bash
# 1. Train the churn model
python src/churn_model.py

# 2. Start the API server
uvicorn src/api:app --reload

# 3. Launch the dashboard (separate terminal)
streamlit run src/dashboard.py
```

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health check |
| `POST` | `/predict` | Score churn risk for a customer |
| `POST` | `/generate-outreach` | Run full agent loop: predict → decide → draft email |
| `GET` | `/queue` | View pending outreach emails for CSM review |

---

## Project Structure

```
cx-renewal-agent/
├── data/
│   ├── synthetic_customers.csv     # Generated CX dataset
│   └── generate_data.py            # Dataset generation script
├── src/
│   ├── monitor.py                  # Customer health signal ingestion
│   ├── churn_model.py              # XGBoost churn prediction model
│   ├── agent.py                    # LLM reasoning & intervention selector
│   ├── email_generator.py          # Claude API personalized email drafts
│   ├── api.py                      # FastAPI endpoints
│   └── dashboard.py                # Streamlit monitoring UI
├── notebooks/
│   └── eda.ipynb                   # Exploratory data analysis
├── models/
│   └── churn_model.json            # Trained XGBoost model artifact
├── requirements.txt
├── .env.example
└── README.md
```

---

## Model Performance

Trained on synthetic dataset of 10,000 customer records with engineered features:

| Metric | Score |
|--------|-------|
| Precision | 0.93 |
| Recall | 0.88 |
| F1 Score | 0.91 |
| AUC-ROC | 0.99 |

---

## Sample Agent Output

**Input:** Customer #4821 — Usage down 40% over 3 months, 2 open support tickets, NPS dropped from 8 to 5, renewal in 45 days.

**Agent Decision:** `INTERVENTION: csm_outreach` — High churn risk (0.87) with declining engagement pattern. Discount alone won't address underlying satisfaction issues. Recommend CSM-led value review before renewal conversation.

**Generated Email (queued for review):**
> Subject: Let's make sure you're getting full value from [Product]
>
> Hi [Name], I noticed your team's usage patterns have shifted recently, and I wanted to reach out personally. With your renewal coming up, I'd love to schedule a 20-minute call to walk through some features that teams in [Industry] have found particularly valuable...

---

## Roadmap

- [ ] Integrate real CRM data source (Salesforce, HubSpot)
- [ ] Add multi-channel outreach (Slack, in-app nudge)
- [ ] Implement feedback loop — track which interventions actually prevent churn
- [ ] A/B test email variants per customer segment
- [ ] Add explainability layer (SHAP values for each churn prediction)

---

## Built With Purpose

This project was designed to demonstrate how **agentic AI** can transform Customer Success and Renewal Sales — moving from reactive firefighting to proactive, data-driven retention at scale.

---

## License

MIT
