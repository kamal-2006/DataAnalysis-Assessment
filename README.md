# Customer Feedback Intelligence System

## Project Overview
This project turns cleaned customer feedback into decision-ready analytics for a food and grocery delivery platform. It performs AI-style enrichment, generates business insight reports, and presents the results in an interactive Streamlit dashboard.

## Features
- Data cleaning and standardization
- AI enrichment for sentiment, category, and summary
- Business report generation
- Interactive dashboard visualization
- Representative customer feedback examples
- Trend, category, rating, and sentiment analysis

## Project Structure
```text
project/
├── app.py
├── dashboard.py
├── clean_feedback.py
├── enrich_feedback.py
├── generate_report.py
├── train_feedback_model.py
├── customer_feedback_cleaned.csv
├── customer_feedback_enriched.csv
├── README.md
└── requirements.txt
├── data_quality_report.txt
├── summary_report.md
├── feedback_model.joblib
├── feedback_model_report.json
├── docs/
│   └── ai_usage_log.md
└── archive/
	├── audit/
	├── intermediate_data/
	└── legacy_scripts/
```

## Installation
Install dependencies with:

```bash
pip install -r requirements.txt
```

## Configuration
If you want to connect a live LLM later, place your API key in an environment variable named `OPENAI_API_KEY`. The current pipeline works without it by using a deterministic enrichment fallback.

## Running the Pipeline
1. Enrich feedback:

```bash
python enrich_feedback.py
```

2. Train the prediction model:

```bash
python train_feedback_model.py
```

3. Generate the report:

```bash
python generate_report.py
```

4. Launch the dashboard:

```bash
python -m streamlit run dashboard.py
```

If `streamlit` is not recognized in your shell, activate the virtual environment first or run the command above with the venv Python executable.

## Folder Layout
- `archive/intermediate_data/` stores one-off intermediate CSV outputs from the cleaning pipeline.
- `archive/legacy_scripts/` stores earlier step scripts that are no longer part of the main POC flow.
- `archive/audit/` stores audit-only artifacts and logs.
- `docs/ai_usage_log.md` stores the AI usage history for the POC.

## Key Design Decisions
- Fixed categories are enforced so analytics stay consistent.
- AI outputs are validated before they are written to disk.
- JSON-like structured enrichment makes downstream processing reliable.
- Timestamps are parsed with safe coercion instead of guessing.
- CSV is used because it is simple, portable, and easy to audit.

## Assumptions
- The cleaned feedback dataset is available in the workspace.
- Enrichment can run with a deterministic fallback if no LLM API is configured.
- The dataset is small enough to process row by row without distributed tools.

## Limitations
- The enrichment layer can still misclassify some sarcastic or ambiguous messages.
- Classification is limited to the predefined categories.
- Real LLM usage requires API access and configuration.
- The dashboard model is only as good as the labeled training data available in the workspace.

## Future Improvements
- Fuzzy duplicate detection
- Multilingual enrichment support
- Dashboard deployment
- Fine-tuned classifier for customer support feedback
