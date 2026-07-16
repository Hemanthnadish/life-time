import os
import uuid
import json
import shutil
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Body
from fastapi.responses import JSONResponse, FileResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import pandas as pd

from .utils import read_dataset, dataset_summary
from .pipeline import train_models, load_model, predict_with_model, feature_importance

app = FastAPI(title='InsightAI Backend')

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = 'uploads'
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Serve frontend static files
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'frontend'))
if os.path.isdir(FRONTEND_DIR):
    app.mount('/static', StaticFiles(directory=FRONTEND_DIR), name='static')


@app.get('/')
def root_redirect():
    return RedirectResponse(url='/static/upload.html')


def get_upload_meta(file_id: str) -> Dict[str, Any]:
    meta_path = os.path.join(UPLOAD_DIR, f'{file_id}.meta.json')
    if not os.path.exists(meta_path):
        raise HTTPException(status_code=404, detail='file not found')
    with open(meta_path, 'r', encoding='utf-8') as mf:
        return json.load(mf)


def get_dataset(file_id: str):
    meta = get_upload_meta(file_id)
    df = read_dataset(meta['path'])
    return meta, df


def write_model_meta(model_name: str, meta: Dict[str, Any]):
    os.makedirs('models', exist_ok=True)
    meta_path = os.path.join('models', f'{model_name}.meta.json')
    with open(meta_path, 'w', encoding='utf-8') as mf:
        json.dump(meta, mf)


def get_model_meta(model_name: str) -> Dict[str, Any]:
    meta_path = os.path.join('models', f'{model_name}.meta.json')
    if not os.path.exists(meta_path):
        return {}
    with open(meta_path, 'r', encoding='utf-8') as mf:
        return json.load(mf)


@app.post('/upload')
async def upload_file(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ('.csv', '.xls', '.xlsx', '.xlsm'):
        raise HTTPException(status_code=400, detail='Unsupported file type')
    file_id = str(uuid.uuid4())
    dest = os.path.join(UPLOAD_DIR, f'{file_id}{ext}')
    with open(dest, 'wb') as f:
        content = await file.read()
        f.write(content)
    # read and summarize
    try:
        df = read_dataset(dest)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f'Failed to read dataset: {e}')
    summary = dataset_summary(df)
    # simple store mapping
    meta = {'file_id': file_id, 'filename': file.filename, 'path': dest}
    # persist metadata
    meta_path = os.path.join(UPLOAD_DIR, f'{file_id}.meta.json')
    with open(meta_path, 'w', encoding='utf-8') as mf:
        json.dump(meta, mf)
    return JSONResponse({
        'meta': meta,
        'summary': summary,
        'preview': df.head(10).to_dict(orient='records')
    })


@app.get('/uploads')
def list_uploads():
    metas = []
    for fname in os.listdir(UPLOAD_DIR):
        if fname.endswith('.meta.json'):
            try:
                with open(os.path.join(UPLOAD_DIR, fname), 'r', encoding='utf-8') as mf:
                    metas.append(json.load(mf))
            except Exception:
                continue
    metas = sorted(metas, key=lambda m: m.get('filename', ''))
    return JSONResponse({'uploads': metas})


@app.get('/models/{file_id}')
def list_models(file_id: str):
    prefix = f'{file_id}_'
    models = []
    if os.path.isdir('models'):
        for name in os.listdir('models'):
            if name.startswith(prefix) and name.endswith('.joblib'):
                models.append(name)
    return JSONResponse({'models': models})


@app.get('/validate/{file_id}')
def validate(file_id: str):
    _, df = get_dataset(file_id)
    return JSONResponse({
        'summary': dataset_summary(df),
        'preview': df.head(10).to_dict(orient='records')
    })


@app.get('/preview/{file_id}')
def preview(file_id: str, rows: int = 10):
    _, df = get_dataset(file_id)
    return JSONResponse({
        'summary': dataset_summary(df),
        'preview': df.head(rows).to_dict(orient='records')
    })


@app.post('/train')
def train(file_id: str = Form(...), target: str = Form(...)):
    meta, df = get_dataset(file_id)
    if target not in df.columns:
        raise HTTPException(status_code=400, detail='target column not found')
    result = train_models(df, target)
    best_model = result.get('best_model')
    if best_model:
        model_name = f'{file_id}_{best_model}.joblib'
        os.makedirs('models', exist_ok=True)
        shutil.copy(result['model_path'], os.path.join('models', model_name))
        result['model_name'] = model_name
        result['model_path'] = os.path.join('models', model_name)
        write_model_meta(model_name, {
            'file_id': file_id,
            'target': target,
            'model_type': best_model,
            'metrics': result.get('metrics', {}),
            'filename': meta.get('filename'),
        })
    else:
        result['model_name'] = None
    return JSONResponse(result)


@app.get('/download_model')
def download_model(name: str):
    path = os.path.join('models', name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail='model not found')
    return FileResponse(path, media_type='application/octet-stream', filename=name)


@app.post('/predict')
def predict(file_id: str = Form(...), model_name: str = Form(None)):
    meta, df = get_dataset(file_id)
    if model_name is None:
        prefix = f'{file_id}_'
        candidates = [name for name in os.listdir('models') if name.startswith(prefix) and name.endswith('.joblib')]
        if not candidates:
            raise HTTPException(status_code=404, detail='model not found')
        model_name = sorted(candidates)[-1]
    model_path = os.path.join('models', model_name)
    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail='model not found')
    model = load_model(model_path)
    feature_cols = None
    try:
        pre = model.named_steps.get('pre')
        if hasattr(pre, 'feature_names_in_'):
            feature_cols = list(pre.feature_names_in_)
    except Exception:
        feature_cols = None
    if feature_cols is None and hasattr(model, 'feature_names_in_'):
        feature_cols = list(model.feature_names_in_)
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c != get_model_meta(model_name).get('target')]
    X = df[feature_cols].copy() if feature_cols else df.copy()
    preds = model.predict(X)
    df_out = df.copy()
    df_out['prediction'] = preds
    out_path = os.path.join(UPLOAD_DIR, f'{file_id}_predictions.csv')
    df_out.to_csv(out_path, index=False)
    return JSONResponse({'model_name': model_name, 'predictions_file': out_path, 'preview': df_out.head(10).to_dict(orient='records')})


@app.get('/download_predictions')
def download_predictions(path: str):
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail='file not found')
    return FileResponse(path, media_type='text/csv', filename=os.path.basename(path))


@app.post('/explain')
def explain(model_name: str = Form(...), input_index: int = Form(0), file_id: str = Form(...)):
    model_path = os.path.join('models', model_name)
    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail='model not found')
    model = load_model(model_path)

    _, df = get_dataset(file_id)
    preprocessor = None
    try:
        preprocessor = model.named_steps.get('pre')
    except Exception:
        preprocessor = None
    X = df.copy()
    fi = []
    try:
        fi = feature_importance(model, preprocessor, X)
    except Exception:
        fi = []
    explanation = [{'feature': name, 'importance': float(val)} for name, val in fi[:5]]
    return JSONResponse({'feature_importance': explanation})


@app.get('/insights')
def insights(file_id: str = None):
    # If file_id provided, compute simple KPIs from dataset; otherwise return placeholder sample metrics.
    if file_id:
        meta_path = os.path.join(UPLOAD_DIR, f'{file_id}.meta.json')
        if not os.path.exists(meta_path):
            raise HTTPException(status_code=404, detail='file not found')
        with open(meta_path, 'r', encoding='utf-8') as mf:
            meta = json.load(mf)
        df = read_dataset(meta['path'])
        # compute simple KPIs
        kpis = {}
        # revenue: sum of Total_Amount if present
        if 'Total_Amount' in df.columns:
            kpis['revenue'] = int(df['Total_Amount'].sum())
            kpis['avg_order'] = float(df['Total_Amount'].mean())
        else:
            kpis['revenue'] = None
            kpis['avg_order'] = None
        # active users: unique Customer_ID
        if 'Customer_ID' in df.columns:
            kpis['active_users'] = int(df['Customer_ID'].nunique())
        else:
            kpis['active_users'] = None
        # simple churn proxy: percent of customers with only 1 purchase
        if 'Customer_ID' in df.columns:
            counts = df.groupby('Customer_ID').size()
            churn_pct = float((counts==1).sum()) / float(len(counts)) * 100.0
            kpis['churn_risk_pct'] = round(churn_pct,2)
        else:
            kpis['churn_risk_pct'] = None
        # top product
        if 'Product' in df.columns:
            top = df.groupby('Product')['Total_Amount' if 'Total_Amount' in df.columns else df.columns[0]].sum().idxmax()
            kpis['top_product'] = str(top)
        else:
            kpis['top_product'] = None
        kpis['notes'] = f'KPIs computed from {meta.get("filename")}'
        return JSONResponse(kpis)

    # fallback sample metrics
    data = {
        'revenue': 1284500,
        'revenue_delta_pct': 12.5,
        'active_users': 42100,
        'churn_risk_pct': 2.1,
        'notes': 'Sample insights generated from latest dataset. Replace with real pipeline output.'
    }
    return JSONResponse(data)


@app.post('/ai_query')
def ai_query(query: str = Form(...), file_id: str = Form(None)):
    if not file_id:
        return JSONResponse({'reply': 'Please select or upload a dataset first on the Upload page.'})
    try:
        meta, df = get_dataset(file_id)
    except HTTPException as e:
        return JSONResponse({'reply': f'Missing dataset: {e.detail}'})

    q = query.lower()
    if 'lifetime value' in q or 'customer lifetime value' in q or 'clv' in q:
        if 'Customer_ID' in df.columns and 'Total_Amount' in df.columns:
            lifetime = df.groupby('Customer_ID')['Total_Amount'].sum().sort_values(ascending=False)
            top_customer = lifetime.index[0]
            top_value = float(lifetime.iloc[0])
            return JSONResponse({'reply': f'Customer lifetime value is highest for {top_customer} at {top_value:.2f}. Overall average CLV is {lifetime.mean():.2f}.'})
        return JSONResponse({'reply': 'This dataset does not contain Customer_ID and Total_Amount columns needed for CLV.'})

    if 'top product' in q or 'best selling' in q or 'most sold' in q:
        if 'Product' in df.columns and 'Total_Amount' in df.columns:
            top = df.groupby('Product')['Total_Amount'].sum().idxmax()
            amount = float(df.groupby('Product')['Total_Amount'].sum().max())
            return JSONResponse({'reply': f'Top product by revenue is {top} with total sales of {amount:.2f}.'})
        return JSONResponse({'reply': 'Top product cannot be computed without Product and Total_Amount columns.'})

    if 'recommend' in q or 'churn' in q or 'customer split' in q:
        recommendations = []
        if 'Gender' in df.columns:
            recommendations.append('Review campaign performance by Gender to improve conversion rates.')
        if 'Membership' in df.columns:
            recommendations.append('Prioritize higher-value membership segments for retention offers.')
        if 'City' in df.columns:
            top_city = df.groupby('City')['Total_Amount'].sum().idxmax() if 'Total_Amount' in df.columns else None
            if top_city:
                recommendations.append(f'Focus on {top_city} city as a high-revenue segment.')
        if not recommendations:
            recommendations.append('Analyze customer purchase patterns and segment by behavior or geography.')
        return JSONResponse({'reply': 'Recommendations: ' + ' '.join(recommendations)})

    if 'train' in q or 'model' in q or 'prediction' in q:
        if 'Total_Amount' in df.columns:
            return JSONResponse({'reply': 'Use the ML page to train a model on a target column like Total_Amount or Customer segment. After training, use Predict for sample output.'})
        return JSONResponse({'reply': 'Please select a target column on the ML page and train the model first.'})

    return JSONResponse({'reply': f'I can help with dataset insights, product ranking, CLV, and recommendations. Try asking "Customer Lifetime Value" or "Top product".'})


@app.post('/import_local')
def import_local(path: str = Body(...)):
    # Import a file from local disk into uploads/ and create metadata (dev helper)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail='source file not found')
    ext = os.path.splitext(path)[1].lower()
    if ext not in ('.csv', '.xls', '.xlsx', '.xlsm'):
        raise HTTPException(status_code=400, detail='unsupported file type')
    file_id = str(uuid.uuid4())
    dest = os.path.join(UPLOAD_DIR, f'{file_id}{ext}')
    try:
        shutil.copy(path, dest)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'failed to copy file: {e}')
    # read and summarize
    try:
        df = read_dataset(dest)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f'Failed to read dataset: {e}')
    summary = dataset_summary(df)
    meta = {'file_id': file_id, 'filename': os.path.basename(path), 'path': dest}
    meta_path = os.path.join(UPLOAD_DIR, f'{file_id}.meta.json')
    with open(meta_path, 'w', encoding='utf-8') as mf:
        json.dump(meta, mf)
    return JSONResponse({'meta': meta, 'summary': summary, 'preview': df.head(10).to_dict(orient='records')})



