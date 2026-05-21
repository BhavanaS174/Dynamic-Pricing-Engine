# Dynamic Pricing Engine

Dynamic pricing engine for e-commerce: demand-based pricing, competitor signals, flash sales, and a FastAPI + Streamlit stack.

## Setup

```bash
pip install -r requirements.txt
python generate_data.py
python train_models.py
```

## Run

```bash
# API
uvicorn api.main:app --reload

# Dashboard
streamlit run dashboard.py
```
