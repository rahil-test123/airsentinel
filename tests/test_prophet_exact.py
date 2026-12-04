"""L'optimisation du replay évalue exactement Prophet, sans changer les agents."""
import joblib
from forecasting.stockage import charger
import numpy as np
import pandas as pd
from forecasting.features import build_features
from forecasting.models import predict,prophet_frame


def test_numpy_prophet_matches_official_predict():
    models=charger('models/prophet.joblib')
    raw=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])
    d,x=build_features(raw,sorted(raw.station.unique()))
    valid=x.notna().all(axis=1)&d.split.eq('test')
    for h in [24,48]:
        indices=[]
        for station in sorted(raw.station.unique()):
            indices.extend(d.loc[valid&d.station.eq(station)].sample(20,random_state=31).sort_values('timestamp').index)
        meta,features=d.loc[indices],x.loc[indices]
        actual=predict('Prophet',models,h,meta,features)
        expected=[]
        for station in sorted(raw.station.unique()):
            mask=meta.station.eq(station)
            expected.extend(models[h][station].predict(prophet_frame(meta.loc[mask],features.loc[mask])).yhat)
        np.testing.assert_allclose(actual,np.clip(expected,0,1000),rtol=1e-9,atol=1e-6)
