"""Ajoute le modèle de secours (sans météo prévue) au bundle existant, sans ré-entraîner les autres modèles.

Reproduit exactement la partie « secours » d'entrainer_previsionniste.py : mêmes données, mêmes 5 plis,
même modèle XGBoost final (models/xgboost.joblib). Utile pour ne pas relancer Prophet sur 5 saisons.
"""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os
os.chdir(ROOT)
import joblib
from forecasting.stockage import charger, sauver
import numpy as np
import pandas as pd
from entrainer_previsionniste import ajuster, prevoir, secours_sans_meteo, save_json
from forecasting.features import HORIZONS, supervised, partitions, features_meteo
from forecasting import meteo_prevue
from forecasting.protocole import masques_plis, masque_final


def main():
    raw = pd.read_csv('data/reference_clean.csv', parse_dates=['timestamp'])
    prev = meteo_prevue.charger()
    stations = sorted(raw.station.unique())
    d, x = supervised(raw, stations)
    xm = {h: features_meteo(d, x, meteo_prevue.pour_horizon(prev, h)) for h in HORIZONS}
    valide = d.complete & xm[24].notna().all(axis=1) & xm[48].notna().all(axis=1)
    test = partitions(d)['test'] & valide
    plis = masques_plis(d, valide)
    oof = {('XGBoost', h): [] for h in HORIZONS}
    for nom_pli, fit, ev in plis:
        for h in HORIZONS:
            mod = ajuster('XGBoost', h, fit, d, x, xm, stations)
            p = prevoir('XGBoost', h, mod, ev, d, x, xm)
            oof['XGBoost', h].append(pd.DataFrame({'idx': np.flatnonzero(ev.to_numpy()), 'y': d.loc[ev, f'y_{h}'].to_numpy(), 'p': p}))
            print(nom_pli, h, 'ok', flush=True)
    finaux = {'XGBoost': charger('models/xgboost.joblib')}
    predictions = {('XGBoost', h): prevoir('XGBoost', h, finaux['XGBoost'][h], test, d, x, xm) for h in HORIZONS}
    e2 = json.loads(Path('resultats/E2_prevision.json').read_text(encoding='utf-8'))
    for h in HORIZONS:  # contrôle : le modèle final est bien celui évalué dans E2
        mae = float(np.mean(np.abs(predictions['XGBoost', h] - d.loc[test, f'y_{h}'].to_numpy())))
        assert abs(mae - e2['modeles']['XGBoost'][str(h)]['test']['MAE']) < 1e-6, (h, mae)
    sec = secours_sans_meteo(oof, finaux, predictions, d, test)
    bundle = charger('models/previsionniste.joblib')
    bundle['secours'] = sec['bundle']
    sauver(bundle, 'models/previsionniste.joblib')
    e2['secours_sans_meteo'] = sec['resultat']
    save_json('resultats/E2_prevision.json', e2)
    print(json.dumps(sec['resultat'], ensure_ascii=False)[:600])


if __name__ == '__main__':
    main()
