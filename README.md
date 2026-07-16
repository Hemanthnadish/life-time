# InsightAI Backend

Lightweight FastAPI backend and ML pipeline for the Smart Customer Analytics frontend.

Getting started

1. Create a Python virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

2. Run the API server:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

3. Serve the frontend

The backend will automatically serve the frontend static files if you place them under the `frontend/` folder. After starting the server open:

`http://localhost:8000/static/upload.html`

to view the Upload UI. The frontend uses Axios to talk to the API on `http://localhost:8000` by default.

APIs

- `POST /upload` — form file upload (CSV / Excel). Returns file_id and dataset summary.
- `GET /validate/{file_id}` — re-run validation and summary.
- `POST /train` — form body `file_id` and `target` field name. Trains multiple models, selects best, and saves model under `models/`.
- `POST /predict` — form body `file_id` and `model_name` (file name under `models/`). Returns predictions CSV path and preview.
- `POST /explain` — form body `model_name`, `file_id`, `input_index` — returns a feature-importance based explanation.

Notes

- The frontend should call these endpoints via Axios. CORS is enabled for development.
- The ML pipeline uses scikit-learn pipelines and saves models with `joblib` into `models/`.
- This is a minimal, extensible implementation focusing on the ML lifecycle; you can extend models, metrics, and explanation methods (e.g., SHAP) as needed.
