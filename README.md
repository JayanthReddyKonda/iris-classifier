# iris-classifier

Minimal FastAPI backend for serving an Iris classifier (.pkl). The backend accepts JSON feature input and returns predicted class and probabilities. No authentication, no database.

## Quick Start (Windows PowerShell)

1. Create a virtual environment and activate it:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

1. Install all dependencies (backend and frontend from root):

```powershell
pip install requirements.txt
```

1. Start the backend (from the project root):

```powershell
uvicorn backend.main:app --reload --port 8000
```

1. Start the frontend (in another terminal, same venv):

```powershell
streamlit run frontend/app.py
```

The included model `backend/iris_logistic.pkl` is loaded by default. No environment variables are required.

If you want to use a different model file, replace `backend/iris_logistic.pkl` with your model (same filename), or update `backend/main.py` to point to a different path.
