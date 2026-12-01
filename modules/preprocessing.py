import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder

def clean_dataset(df, missing_strategy='Median / mode', duplicates=True):
    out=df.copy()
    before=out.shape
    if duplicates: out=out.drop_duplicates()
    for c in out.columns:
        if out[c].isna().any():
            if pd.api.types.is_numeric_dtype(out[c]):
                val=out[c].median() if missing_strategy=='Median / mode' else out[c].mean() if missing_strategy=='Mean / mode' else 0
            else: val=out[c].mode().iloc[0] if not out[c].mode().empty else 'Unknown'
            out[c]=out[c].fillna(val)
    return out, {'rows_before':before[0], 'rows_after':out.shape[0], 'duplicates_removed':before[0]-out.shape[0] if duplicates else 0}

def encode_dataset(df, categorical, method='One-hot encoding'):
    out=df.copy()
    cols=[c for c in categorical if c in out.columns]
    if method=='One-hot encoding': out=pd.get_dummies(out,columns=cols,dtype=int)
    else:
        for c in cols:
            le=LabelEncoder(); out[c]=le.fit_transform(out[c].astype(str))
    return out

def scale_dataset(df, numeric, method='Standardization (z-score)'):
    out=df.copy(); cols=[c for c in numeric if c in out.columns]
    if cols:
        scaler=StandardScaler() if method.startswith('Standard') else MinMaxScaler()
        out[cols]=scaler.fit_transform(out[cols])
    return out
