import os
import pandas as pd
import numpy as np
from typing import Dict, Any


def read_dataset(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xls", ".xlsx", ".xlsm"):
        return pd.read_excel(path)
    else:
        return pd.read_csv(path)


def dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    summary = {}
    summary['num_rows'] = int(df.shape[0])
    summary['num_columns'] = int(df.shape[1])
    summary['columns'] = []
    total_missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    types = df.dtypes.apply(lambda x: str(x)).to_dict()
    for col in df.columns:
        summary['columns'].append({
            'name': col,
            'dtype': types.get(col, 'object'),
            'missing': int(df[col].isna().sum()),
            'unique': int(df[col].nunique(dropna=True))
        })
    # simple data quality score heuristic
    score = 100
    if summary['num_rows'] > 0:
        score -= int(100 * (total_missing / (summary['num_rows'] * max(1, summary['num_columns']))))
    if duplicates > 0:
        score -= min(20, int(duplicates / max(1, summary['num_rows']) * 100))
    summary['missing_values'] = total_missing
    summary['duplicates'] = duplicates
    summary['dtypes'] = types
    summary['data_quality_score'] = max(0, score)
    return summary
