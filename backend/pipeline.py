import os
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, List

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score, confusion_matrix,
    roc_auc_score, silhouette_score
)


def detect_problem_type(df: pd.DataFrame, target: str) -> str:
    # If target is numeric and has many unique values -> regression
    if pd.api.types.is_numeric_dtype(df[target]):
        if df[target].nunique() > 15:
            return 'regression'
        else:
            return 'classification'
    else:
        return 'classification'


def build_preprocessor(df: pd.DataFrame, target: str) -> ColumnTransformer:
    features = [c for c in df.columns if c != target]
    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]

    num_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ], remainder='drop')
    return preprocessor


def train_models(df: pd.DataFrame, target: str, problem_type: str = None) -> Dict[str, Any]:
    if problem_type is None:
        problem_type = detect_problem_type(df, target)

    X = df.drop(columns=[target])
    y = df[target]

    preprocessor = build_preprocessor(df, target)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results = {}

    if problem_type == 'classification':
        candidates = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'logistic_regression': LogisticRegression(max_iter=1000)
        }
    elif problem_type == 'regression':
        candidates = {
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'linear_regression': LinearRegression()
        }
    else:
        # clustering
        model = KMeans(n_clusters=3, random_state=42)
        pipe = Pipeline([('pre', preprocessor), ('model', model)])
        pipe.fit(X)
        preds = pipe.named_steps['model'].labels_
        score = float(silhouette_score(preprocessor.fit_transform(X), preds))
        model_path = os.path.join('models', 'kmeans.joblib')
        os.makedirs('models', exist_ok=True)
        joblib.dump(pipe, model_path)
        return {'model': 'kmeans', 'model_path': model_path, 'silhouette': score}

    best_score = -np.inf
    best = None

    for name, estimator in candidates.items():
        pipe = Pipeline([('pre', preprocessor), ('model', estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        metrics = {}
        if problem_type == 'classification':
            metrics['accuracy'] = float(accuracy_score(y_test, preds))
            metrics['precision'] = float(precision_score(y_test, preds, average='weighted', zero_division=0))
            metrics['recall'] = float(recall_score(y_test, preds, average='weighted', zero_division=0))
            metrics['f1_score'] = float(f1_score(y_test, preds, average='weighted', zero_division=0))
            try:
                metrics['roc_auc'] = float(roc_auc_score(pd.get_dummies(y_test), pd.get_dummies(preds)))
            except Exception:
                metrics['roc_auc'] = None
            score_val = metrics['f1_score']
        else:
            metrics['mae'] = float(mean_absolute_error(y_test, preds))
            metrics['rmse'] = float(mean_squared_error(y_test, preds, squared=False))
            metrics['r2'] = float(r2_score(y_test, preds))
            score_val = -metrics['rmse']

        results[name] = {'pipeline': pipe, 'metrics': metrics}

        if score_val > best_score:
            best_score = score_val
            best = (name, pipe, metrics)

    # persist best
    os.makedirs('models', exist_ok=True)
    model_name, model_pipe, model_metrics = best
    model_path = os.path.join('models', f'{model_name}.joblib')
    joblib.dump(model_pipe, model_path)

    return {
        'best_model': model_name,
        'model_path': model_path,
        'metrics': model_metrics,
        'all': {k: v['metrics'] for k, v in results.items()}
    }


def load_model(path: str):
    return joblib.load(path)


def predict_with_model(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict(df)


def feature_importance(model, preprocessor: ColumnTransformer, X: pd.DataFrame) -> List[Tuple[str, float]]:
    # try to extract feature importance
    try:
        est = model.named_steps['model']
        if hasattr(est, 'feature_importances_'):
            importances = est.feature_importances_
        elif hasattr(est, 'coef_'):
            importances = np.abs(est.coef_).ravel()
        else:
            return []

        # build feature names
        feature_names = []
        if hasattr(preprocessor, 'transformers_'):
            for name, trans, cols in preprocessor.transformers_:
                if name == 'num':
                    feature_names.extend(cols)
                elif name == 'cat':
                    # get categories from onehot
                    ohe = trans.named_steps.get('onehot')
                    if ohe is not None:
                        cats = ohe.get_feature_names_out(cols)
                        feature_names.extend(list(cats))
        pairs = list(zip(feature_names, importances))
        pairs_sorted = sorted(pairs, key=lambda x: x[1], reverse=True)
        return pairs_sorted
    except Exception:
        return []
