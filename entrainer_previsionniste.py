"""E2/E3 reproductibles : python entrainer_previsionniste.py (CPU, aucune API).

Version 3 :
- quatre candidats : persistance, XGBoost, Prophet, et XGBoost avec météo prévue
  (variables étendues + prévision météo émise à l'heure de l'origine) ;
- sélection sur 5 saisons successives (origine glissante) au lieu de deux mois d'hiver ;
- intervalles à 90 % réglés par niveau prévu sur une année d'erreurs hors entraînement ;
- modèle final ré-entraîné sur toute la période d'entraînement, test unique ensuite.
"""
import hashlib
import importlib.metadata
import json
import logging
import os
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
import joblib
from forecasting.stockage import sauver
import numpy as np
import pandas as pd
from prophet import Prophet
from xgboost import XGBRegressor
from forecasting.features import HORIZONS, supervised, partitions, features_meteo
from forecasting.models import PROPHET_FEATURES, prophet_frame, predict, metrics, classification_complete
from forecasting import meteo_prevue
from forecasting.protocole import PLIS, masques_plis, masque_final, intervalles_par_classe, appliquer_intervalles

logging.getLogger('cmdstanpy').setLevel(logging.WARNING)
CANDIDATS = ['Persistence', 'XGBoost', 'Prophet', 'XGBoost_meteo']


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding='utf-8')


def nouveau_xgb(meteo=False):
    if meteo:
        return XGBRegressor(n_estimators=600, max_depth=6, learning_rate=.04, min_child_weight=20, subsample=.85,
                            colsample_bytree=.8, reg_lambda=10, objective='reg:squarederror', tree_method='hist',
                            n_jobs=4, random_state=31)
    return XGBRegressor(n_estimators=450, max_depth=6, learning_rate=.04, min_child_weight=20, subsample=.85,
                        colsample_bytree=.9, reg_lambda=10, objective='reg:squarederror', tree_method='hist',
                        n_jobs=4, random_state=31)


def ajuster(nom, h, mask, d, x, xm, stations, cible=None):
    """Entraîne un candidat pour l'horizon h sur les origines `mask` (cible : y_h par défaut)."""
    y = d[cible or f'y_{h}']
    if nom == 'Persistence':
        return None
    if nom == 'XGBoost':
        return nouveau_xgb().fit(x.loc[mask], y.loc[mask])
    if nom == 'XGBoost_meteo':
        return nouveau_xgb(True).fit(xm[h].loc[mask], y.loc[mask])
    out = {}
    for station in stations:
        m = mask & d.station.eq(station)
        mod = Prophet(growth='flat', daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=8,
                      uncertainty_samples=0)
        for c in PROPHET_FEATURES:
            mod.add_regressor(c, prior_scale=.5)
        mod.fit(prophet_frame(d.loc[m], x.loc[m], y.loc[m]), seed=31)
        out[station] = mod
    return out


def prevoir(nom, h, modele, mask, d, x, xm, journalier=False):
    if nom == 'Persistence' and journalier:
        return x.loc[mask, 'pm25_roll24_mean'].to_numpy(dtype=float)
    entree = xm[h] if nom == 'XGBoost_meteo' else x
    return predict(nom, {h: modele}, h, d.loc[mask], entree.loc[mask])


def secours_sans_meteo(oof, finaux, predictions, d, test, nom='XGBoost'):
    """Modèle de secours (sans météo prévue) et ses intervalles, réglés comme ceux du modèle retenu
    sur les erreurs hors entraînement des 5 saisons. Évalué sur le même test, sans rien choisir sur le test."""
    regles, res = {}, {'modele': nom, 'usage': 'Prévision météo indisponible à l’heure du cycle', 'horizons': {}}
    for h in HORIZONS:
        o = pd.concat(oof[nom, h])
        regles[h] = intervalles_par_classe(o.p.to_numpy(), o.y.to_numpy())
        p = predictions[nom, h]
        y = d.loc[test, f'y_{h}'].to_numpy()
        low, high = appliquer_intervalles(p, regles[h])
        res['horizons'][str(h)] = {**metrics(y, p), 'couverture_test': float(((y >= low) & (y <= high)).mean()),
                                   'largeur_moyenne_test': float((high - low).mean()), 'rayons': regles[h]['rayons']}
    return {'bundle': {'nom': nom, 'models': {h: finaux[nom][h] for h in HORIZONS}, 'interval': regles}, 'resultat': res}


def run():
    for p in ['models', 'resultats', 'figures', 'outputs/forecasting']:
        Path(p).mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv('data/reference_clean.csv', parse_dates=['timestamp'])
    cleaning = json.loads(Path('data/journal_nettoyage.json').read_text(encoding='utf-8'))
    assert cleaning.get('version_nettoyage', '').startswith('causal_'), 'Regénérer les données causales avant apprentissage'
    if not Path(meteo_prevue.FICHIER).exists():
        meteo_prevue.generer()
    prev = meteo_prevue.charger()
    stations = sorted(raw.station.unique())
    d, x = supervised(raw, stations)
    xm = {h: features_meteo(d, x, meteo_prevue.pour_horizon(prev, h)) for h in HORIZONS}
    # Mêmes origines pour tous les candidats et les deux horizons
    valide = d.complete & xm[24].notna().all(axis=1) & xm[48].notna().all(axis=1)
    test = partitions(d)['test'] & valide
    plis = masques_plis(d, valide)
    final = masque_final(d, valide)
    print('Plis :', {n: (int(f.sum()), int(e.sum())) for n, f, e in plis}, 'final', int(final.sum()), 'test', int(test.sum()), flush=True)

    # 1. Évaluation sur 5 saisons, origine glissante
    oof = {(n, h): [] for n in CANDIDATS for h in HORIZONS}
    par_pli = {n: {h: {} for h in HORIZONS} for n in CANDIDATS}
    for nom_pli, fit, ev in plis:
        for h in HORIZONS:
            y = d.loc[ev, f'y_{h}'].to_numpy()
            for n in CANDIDATS:
                t = time.perf_counter()
                mod = ajuster(n, h, fit, d, x, xm, stations)
                p = prevoir(n, h, mod, ev, d, x, xm)
                par_pli[n][h][nom_pli] = {**metrics(y, p), 'secondes': time.perf_counter() - t}
                oof[n, h].append(pd.DataFrame({'idx': np.flatnonzero(ev.to_numpy()), 'y': y, 'p': p}))
                print(f'{nom_pli:15s} +{h} {n:14s} MAE {par_pli[n][h][nom_pli]["MAE"]:.2f}', flush=True)

    # 2. Sélection : MAE moyenne des 5 saisons
    selection_score = {n: {h: float(np.mean([v['MAE'] for v in par_pli[n][h].values()])) for h in HORIZONS} for n in CANDIDATS}
    selected = {h: min(CANDIDATS, key=lambda n: selection_score[n][h]) for h in HORIZONS}
    print('Sélection :', selected, flush=True)

    # 3. Modèles finaux sur toute la période d'entraînement
    finaux, durees = {n: {} for n in CANDIDATS}, {n: {} for n in CANDIDATS}
    for n in CANDIDATS:
        for h in HORIZONS:
            t = time.perf_counter()
            finaux[n][h] = ajuster(n, h, final, d, x, xm, stations)
            durees[n][h] = time.perf_counter() - t
    sauver(finaux['XGBoost'], 'models/xgboost.joblib')
    sauver(finaux['Prophet'], 'models/prophet.joblib')
    sauver(finaux['XGBoost_meteo'], 'models/xgboost_meteo.joblib')

    # 4. Intervalles par niveau prévu, réglés sur les erreurs hors entraînement des 5 plis
    intervalles, result_iv = {}, {}
    result = {'protocole': {
        'timezone': 'Asia/Shanghai (UTC+8), timestamps CSV locaux sans timezone',
        'candidats': CANDIDATS,
        'selection': 'MAE moyenne sur 5 plis saisonniers à origine glissante : ' + ', '.join(f'{n} ({a} au {b})' for n, a, b in PLIS),
        'purge': 'Chaque pli est appris sur les origines dont la cible +48 h précède le pli ; aucune cible ne traverse une frontière',
        'calibration_intervalles': 'Erreurs hors entraînement des 5 plis (une année), un rayon à 90 % par tiers de niveau prévu',
        'refit': True, 'fin_entrainement_final': '2016-03-01 (cibles +48 h comprises)',
        'test': 'origines 2016-03-01 à 2017-02-26 23:00, cibles dans le test, évalué une seule fois',
        'meteo_prevue': {'nature': 'Prévisions météo simulées (observations futures + erreurs réalistes) en rejeu historique ; '
                                   'Open-Meteo en fonctionnement réel', 'parametres': meteo_prevue.parametres()},
        'version_nettoyage': cleaning['version_nettoyage'],
        'n': {'plis': {n: int(e.sum()) for n, _, e in plis}, 'final': int(final.sum()), 'test': int(test.sum())}},
        'modeles': {}, 'selection': {str(h): selected[h] for h in HORIZONS}, 'intervalles': {}}
    predictions = {}
    for n in CANDIDATS:
        result['modeles'][n] = {}
        for h in HORIZONS:
            o = pd.concat(oof[n, h])
            rec = {'entrainement_s': durees[n][h], 'plis': par_pli[n][h],
                   'selection': {**metrics(o.y, o.p), 'MAE_moyenne_saisons': selection_score[n][h]},
                   'calibration': metrics(o.y, o.p)}
            t = time.perf_counter()
            p = prevoir(n, h, finaux[n][h], test, d, x, xm)
            dur = time.perf_counter() - t
            predictions[n, h] = p
            y = d.loc[test, f'y_{h}'].to_numpy()
            sc = metrics(y, p)
            sc['inference_s'], sc['inference_ms_par_ligne'] = dur, dur * 1000 / len(p)
            sc['par_station'] = {s: metrics(y[d.loc[test].station.eq(s)], p[d.loc[test].station.eq(s)]) for s in stations}
            measured = d.loc[test, f'target_flag_{h}'].eq(0).to_numpy()
            strict = measured & d.loc[test, 'history_measured'].to_numpy()
            sc['cibles_mesurees'] = metrics(y[measured], p[measured])
            sc['historique_pm25_et_cible_mesures'] = metrics(y[strict], p[strict])
            rec['test'] = sc
            result['modeles'][n][str(h)] = rec
    rows = []
    for h in HORIZONS:
        n = selected[h]
        o = pd.concat(oof[n, h])
        regle = intervalles_par_classe(o.p.to_numpy(), o.y.to_numpy())
        intervalles[h] = regle
        p = predictions[n, h]
        low, high = appliquer_intervalles(p, regle)
        y = d.loc[test, f'y_{h}'].to_numpy()
        k = np.digitize(p, regle['bornes'])
        result['intervalles'][str(h)] = {'methode': 'Conformal par classe de niveau prévu (3 classes), erreurs hors entraînement sur 5 saisons',
            'nominal': .9, 'bornes_classes': regle['bornes'], 'rayons': regle['rayons'], 'n_calibration': regle['n'],
            'couverture_test': float(((y >= low) & (y <= high)).mean()),
            'couverture_par_classe': [float(((y >= low) & (y <= high))[k == i].mean()) for i in range(len(regle['rayons']))],
            'largeur_moyenne_test': float((high - low).mean()),
            'limite': 'Couverture empirique ; dépendance temporelle, sans garantie formelle hors échangeabilité',
            'par_station': {s: float(((y >= low) & (y <= high))[d.loc[test].station.eq(s)].mean()) for s in stations}}
        meta = d.loc[test, ['timestamp', 'station', f'target_time_{h}', f'y_{h}', f'daily_mean_{h}', f'target_flag_{h}', 'history_measured']].copy()
        meta.columns = ['emise_a', 'station', 'cible', 'reel', 'moyenne24_reelle_cible', 'target_flag', 'history_measured']
        meta['horizon_h'], meta['modele'] = h, n
        meta['pm25_pred'], meta['pm25_low'], meta['pm25_high'] = p, low, high
        for c in CANDIDATS:
            meta[c] = predictions[c, h]
        rows.append(meta)
    # Secours sans météo prévue : utilisé si la prévision météo est indisponible au moment du cycle
    secours = secours_sans_meteo(oof, finaux, predictions, d, test)
    result['secours_sans_meteo'] = secours['resultat']
    # Robustesse : même modèle, prévisions météo deux fois moins bonnes, ou parfaites
    robustesse = {}
    for facteur in (0.0, 2.0):
        alt = meteo_prevue.simuler(raw, facteur=facteur)
        robustesse[str(facteur)] = {}
        for h in HORIZONS:
            xa = features_meteo(d, x, meteo_prevue.pour_horizon(alt, h))
            p = predict('XGBoost_meteo', {h: finaux['XGBoost_meteo'][h]}, h, d.loc[test], xa.loc[test])
            robustesse[str(facteur)][str(h)] = metrics(d.loc[test, f'y_{h}'].to_numpy(), p)
    result['robustesse_meteo'] = {'explication': 'Modèle XGBoost_meteo entraîné avec le niveau d’erreur normal (facteur 1), '
                                  'testé avec une météo parfaite (0) ou deux fois plus fausse (2)',
                                  'facteur_1': {str(h): result['modeles']['XGBoost_meteo'][str(h)]['test'] for h in HORIZONS},
                                  **{f'facteur_{k}': v for k, v in robustesse.items()}}
    out = pd.concat(rows, ignore_index=True)
    out.to_csv('outputs/forecasting/predictions_test.csv', index=False)
    provenance = {'reference_sha256': hashlib.sha256(Path('data/reference_clean.csv').read_bytes()).hexdigest(),
        'meteo_prevue_sha256': hashlib.sha256(Path(meteo_prevue.FICHIER).read_bytes()).hexdigest(),
        'version_nettoyage': cleaning['version_nettoyage'], 'source_uci_sha256': cleaning['source_sha256'],
        'nettoyage_script_sha256': hashlib.sha256(Path('nettoyage_donnees.py').read_bytes()).hexdigest(),
        'versions': {p: importlib.metadata.version(p) for p in ['pandas', 'numpy', 'scikit-learn', 'xgboost', 'prophet', 'joblib']}}
    bundle = {'schema_version': 2, 'models': {h: finaux[selected[h]][h] for h in HORIZONS}, 'selected': selected,
              'stations': stations, 'features': x.columns.tolist(),
              'features_meteo': {h: xm[h].columns.tolist() for h in HORIZONS},
              'interval': intervalles,
              'interval_radius': {h: max(intervalles[h]['rayons']) for h in HORIZONS},
              'coverage_nominal': .9, 'protocol': result['protocole'], 'provenance': provenance,
              'secours': secours['bundle']}
    sauver(bundle, 'models/previsionniste.joblib')
    result['provenance'] = provenance
    save_json('resultats/E2_prevision.json', result)

    # E3 horaire au seuil 75 : mesures robustes + références simples
    e3 = {'definition_interface': 'pm25(t+h)>75 : seuil horaire, pas une norme journalière',
          'mesures': 'précision, rappel, F1, exactitude équilibrée, MCC, ROC-AUC et PR-AUC ; '
                     'MCC = 0 et exactitude équilibrée = 0,5 pour une règle qui répond toujours pareil',
          'horizons': {}}
    mistakes = []
    for h, g in out.groupby('horizon_h'):
        e3['horizons'][str(h)] = {}
        for n in CANDIDATS:
            e3['horizons'][str(h)][n] = {'horaire': classification_complete(g.reel, g[n], 75),
                                         'journalier_proxy': classification_complete(g.moyenne24_reelle_cible, g[n], 75)}
        e3['horizons'][str(h)]['Toujours_depassement'] = {'horaire': classification_complete(g.reel, np.full(len(g), 76.), 75)}
        bad = g.loc[g.pm25_pred.gt(75).ne(g.reel.gt(75)), ['emise_a', 'station', 'cible', 'horizon_h', 'reel', 'pm25_pred']].copy()
        bad['type_erreur'] = np.where(bad.pm25_pred.gt(75), 'faux_positif', 'faux_negatif')
        mistakes.append(bad)
    pd.concat(mistakes).to_csv('outputs/forecasting/erreurs_pics.csv', index=False)
    save_json('resultats/E3_detection_pics.json', e3)
    for h in HORIZONS:
        n = selected[h]
        print(h, n, {k: round(v, 3) for k, v in result['modeles'][n][str(h)]['test'].items() if k in ('MAE', 'RMSE', 'R2')},
              'couverture', round(result['intervalles'][str(h)]['couverture_test'], 3), flush=True)


if __name__ == '__main__':
    run()
