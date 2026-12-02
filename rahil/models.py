"""Adaptateurs sérialisables et métriques expérimentales."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROPHET_FEATURES = ['pm25_now','pm25_lag_1','pm25_lag_24','pm25_lag_48',
                    'pm25_roll24_mean','pm25_roll24_std','temperature','humidity',
                    'dewpoint','pressure','rain','wind_speed','wind_sin','wind_cos']


def prophet_frame(meta,x,y=None):
    p = x[PROPHET_FEATURES].copy()
    p['ds'] = meta.timestamp.to_numpy()
    if y is not None:
        p['y'] = np.asarray(y)
    return p.reset_index(drop=True)


def predict(model_name, models, h, meta, x):
    if model_name == 'Persistence':
        out = x.pm25_now.to_numpy()
    elif model_name == 'XGBoost':
        out = models[h].predict(x)
    elif model_name == 'Prophet':
        out = np.empty(len(meta))
        fourier_cache={}
        # positions plutôt que labels pour conserver l'ordre de l'appelant
        for station in sorted(meta.station.unique()):
            positions = np.flatnonzero(meta.station.to_numpy()==station)
            model=models[h][station]
            if (model.growth=='flat' and model.seasonality_mode=='additive'
                and model.holidays is None and not model.country_holidays
                and all(v['mode']=='additive' and v['condition_name'] is None for v in model.seasonalities.values())
                and all(v['mode']=='additive' for v in model.extra_regressors.values())):
                # Même modèle Prophet; évaluation exacte de la forme additive,
                # sans recalculer tous les tableaux de composantes à chaque cycle.
                parts=[]
                station_features=x.iloc[positions]
                for spec in model.seasonalities.values():
                    key=(spec['period'],spec['fourier_order'])
                    if key not in fourier_cache:
                        fourier_cache[key]=model.fourier_series(meta.timestamp.reset_index(drop=True),*key)
                    parts.append(fourier_cache[key][positions])
                for col,spec in model.extra_regressors.items():
                    # Conserver aussi les arrondis float32 de setup_dataframe.
                    values=((station_features[col]-spec['mu'])/spec['std']).to_numpy()
                    parts.append(values[:,None])
                design=np.concatenate(parts,axis=1)
                beta=model.params['beta'].mean(axis=0)*model.y_scale
                floor=model.y_min if model.scaling=='minmax' else 0.
                intercept=float(model.params['m'].mean()*model.y_scale+floor)
                out[positions]=design@beta+intercept
            else:
                p = prophet_frame(meta.iloc[positions],x.iloc[positions])
                out[positions] = model.predict(p).yhat.to_numpy()
    else:
        raise ValueError(model_name)
    return np.clip(np.asarray(out,dtype=float),0,1000)


def metrics(y,p):
    return {'n':len(y),'MAE':float(mean_absolute_error(y,p)),
            'RMSE':float(np.sqrt(mean_squared_error(y,p))),'R2':float(r2_score(y,p)),
            'biais':float(np.mean(np.asarray(p)-np.asarray(y)))}


def radius(residuals, coverage=.90):
    r = np.sort(np.abs(residuals))
    if not len(r):
        raise ValueError('Calibration vide')
    rank = min(int(np.ceil((len(r)+1)*coverage)),len(r))-1
    return float(r[rank])
