"""E2/E3 reproductibles : python entrainer_previsionniste.py (CPU, aucune API)."""
import hashlib
import importlib.metadata
import json
import logging
import os
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS','4')
import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from xgboost import XGBRegressor
from rahil.features import HORIZONS, supervised, partitions
from rahil.models import PROPHET_FEATURES, prophet_frame, predict, metrics, radius

logging.getLogger('cmdstanpy').setLevel(logging.WARNING)


def save_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8')


def run():
    for p in ['models','resultats','figures','outputs/rahil']:
        Path(p).mkdir(parents=True,exist_ok=True)
    raw = pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])
    cleaning=json.loads(Path('data/journal_nettoyage.json').read_text(encoding='utf-8'))
    assert cleaning.get('version_nettoyage','').startswith('causal_'), 'Regénérer les données causales avant apprentissage'
    stations = sorted(raw.station.unique())
    d,x = supervised(raw,stations)
    masks = partitions(d)
    print('Partitions purgées:',{k:int(v.sum()) for k,v in masks.items()},flush=True)
    fitted,times = {'Persistence':{}},{'Persistence':{h:0.0 for h in HORIZONS}}
    fitted['XGBoost'], times['XGBoost'] = {},{}
    for h in HORIZONS:
        t = time.perf_counter()
        model = XGBRegressor(n_estimators=450,max_depth=6,learning_rate=.04,
            min_child_weight=20,subsample=.85,colsample_bytree=.9,
            reg_lambda=10,objective='reg:squarederror',tree_method='hist',n_jobs=4,random_state=31)
        model.fit(x.loc[masks['fit']],d.loc[masks['fit'],f'y_{h}'])
        fitted['XGBoost'][h] = model
        times['XGBoost'][h] = time.perf_counter()-t
        print(f'XGBoost +{h}: {times["XGBoost"][h]:.1f}s',flush=True)
    joblib.dump(fitted['XGBoost'],'models/xgboost_rahil.joblib',compress=3)
    fitted['Prophet'],times['Prophet'] = {},{}
    for h in HORIZONS:
        fitted['Prophet'][h] = {}
        t = time.perf_counter()
        for station in stations:
            mask = masks['fit'] & d.station.eq(station)
            # Régression directe y(t+h) sur saisonnalité à t et mesures connues à t.
            model = Prophet(growth='flat',daily_seasonality=True,weekly_seasonality=True,
                            yearly_seasonality=8,uncertainty_samples=0)
            for c in PROPHET_FEATURES:
                model.add_regressor(c,prior_scale=.5)
            model.fit(prophet_frame(d.loc[mask],x.loc[mask],d.loc[mask,f'y_{h}']),seed=31)
            fitted['Prophet'][h][station] = model
            print(f'Prophet +{h}: {station}',flush=True)
        times['Prophet'][h] = time.perf_counter()-t
    joblib.dump(fitted['Prophet'],'models/prophet_rahil.joblib',compress=3)
    result = {'protocole':{
        'timezone':'Asia/Shanghai (UTC+8), timestamps CSV locaux sans timezone',
        'fit':'2013-03 à novembre 2015; cible +48 strictement avant 2015-12-01',
        'selection':'décembre 2015 - janvier 2016, purge de 48 h',
        'calibration_intervalles':'février 2016, purge de 48 h avant le test',
        'test':'origines 2016-03-01 à 2017-02-26 23:00, cibles dans le test',
        'selection_critere':'MAE sur selection, séparément par horizon',
        'refit':False,'raison_sans_refit':'Conserver un jeu indépendant de calibration des résidus',
        'echantillonnage':'Toutes les heures et les 12 stations, mêmes lignes pour chaque modèle et horizon',
        'prophet':'24 modèles directs (12 stations x 2 horizons), ds=t, y=pm25(t+h), régresseurs observés à t, tendance plate',
        'LSTM':'Bonus non réalisé : priorité à la comparaison obligatoire CPU',
        'fuites_amont':'Nettoyage causal v2 : fenêtres strictement passées, estimation spatiale contemporaine, dernière valeur connue; tests par préfixe et perturbation du futur. La complétion reste une estimation imparfaite.',
        'version_nettoyage':cleaning['version_nettoyage'],
        'n':{k:int(v.sum()) for k,v in masks.items()}},'modeles':{},'selection':{},'intervalles':{}}
    predictions = {}
    for name,models in fitted.items():
        result['modeles'][name] = {}
        for h in HORIZONS:
            record = {'entrainement_s':times[name][h]}
            for part in ['selection','calibration','test']:
                mask = masks[part]
                t = time.perf_counter()
                pred = predict(name,models,h,d.loc[mask],x.loc[mask])
                duration = time.perf_counter()-t
                predictions[name,h,part] = pred
                score = metrics(d.loc[mask,f'y_{h}'],pred)
                score['inference_s'] = duration
                score['inference_ms_par_ligne'] = duration*1000/len(pred)
                score['par_station'] = {s:metrics(d.loc[mask,f'y_{h}'].to_numpy()[d.loc[mask].station.eq(s)],
                    pred[d.loc[mask].station.eq(s)]) for s in stations}
                measured = d.loc[mask,f'target_flag_{h}'].eq(0).to_numpy()
                strict = measured & d.loc[mask,'history_measured'].to_numpy()
                score['cibles_mesurees'] = metrics(d.loc[mask,f'y_{h}'].to_numpy()[measured],pred[measured])
                score['historique_pm25_et_cible_mesures'] = metrics(d.loc[mask,f'y_{h}'].to_numpy()[strict],pred[strict])
                record[part] = score
            result['modeles'][name][str(h)] = record
    selected, selected_models, intervals = {},{},{}
    rows = []
    for h in HORIZONS:
        name = min(fitted,key=lambda n:result['modeles'][n][str(h)]['selection']['MAE'])
        selected[h] = name
        selected_models[h] = fitted[name].get(h)
        residual = d.loc[masks['calibration'],f'y_{h}'].to_numpy()-predictions[name,h,'calibration']
        q = radius(residual)
        intervals[h] = q
        p = predictions[name,h,'test']
        low,high = np.clip(p-q,0,1000),np.clip(p+q,0,1000)
        y = d.loc[masks['test'],f'y_{h}'].to_numpy()
        result['selection'][str(h)] = name
        result['intervalles'][str(h)] = {'methode':'Quantile fini des résidus absolus sur février 2016',
            'nominal':.9,'rayon':q,'n_calibration':len(residual),
            'couverture_test':float(((y>=low)&(y<=high)).mean()),
            'largeur_moyenne_test':float((high-low).mean()),
            'limite':'Couverture empirique; dépendance temporelle et dérive, sans garantie marginale échangeable',
            'par_station':{s:float(((y>=low)&(y<=high))[d.loc[masks['test']].station.eq(s)].mean()) for s in stations}}
        meta = d.loc[masks['test'],['timestamp','station',f'target_time_{h}',f'y_{h}',f'daily_mean_{h}',f'target_flag_{h}','history_measured']].copy()
        meta.columns = ['emise_a','station','cible','reel','moyenne24_reelle_cible','target_flag','history_measured']
        meta['horizon_h'],meta['modele'] = h,name
        meta['pm25_pred'],meta['pm25_low'],meta['pm25_high'] = p,low,high
        for n in fitted:
            meta[n] = predictions[n,h,'test']
        rows.append(meta)
    out = pd.concat(rows,ignore_index=True)
    out.to_csv('outputs/rahil/predictions_test.csv',index=False)
    provenance = {'reference_sha256':hashlib.sha256(Path('data/reference_clean.csv').read_bytes()).hexdigest(),
        'version_nettoyage':cleaning['version_nettoyage'],
        'source_uci_sha256':cleaning['source_sha256'],
        'nettoyage_script_sha256':hashlib.sha256(Path('nettoyage_donnees.py').read_bytes()).hexdigest(),
        'versions':{p:importlib.metadata.version(p) for p in ['pandas','numpy','scikit-learn','xgboost','prophet','joblib']}}
    bundle = {'schema_version':1,'models':selected_models,'selected':selected,'stations':stations,
        'features':x.columns.tolist(),'interval_radius':intervals,'coverage_nominal':.9,
        'protocol':result['protocole'],'provenance':provenance}
    joblib.dump(bundle,'models/previsionniste.joblib',compress=3)
    result['provenance'] = provenance
    save_json('resultats/E2_prevision.json',result)
    e3 = {'definition_interface':'pm25(t+h)>75 : seuil horaire, pas une norme journalière',
          'definition_rapport':'moyenne glissante des 24 h terminant à t+h >75',
          'limite_journaliere':'Le modèle ne produit pas les 24 valeurs futures nécessaires à une moyenne quotidienne. Le diagnostic proxy ci-dessous confronte le même seuil horaire à la classe journalière; ce n’est pas un détecteur journalier entraîné.',
          'horizons':{}}
    mistakes = []
    for h,g in out.groupby('horizon_h'):
        e3['horizons'][str(h)] = {}
        for name in fitted:
            predicted = g[name].gt(75)
            scores = {}
            for definition,y in [('horaire',g.reel.gt(75)),('journalier_proxy',g.moyenne24_reelle_cible.gt(75))]:
                prec,rec,f1,_ = precision_recall_fscore_support(y,predicted,average='binary',zero_division=0)
                tn,fp,fn,tp = confusion_matrix(y,predicted,labels=[False,True]).ravel()
                scores[definition] = {'n':len(y),'precision':float(prec),'recall':float(rec),'F1':float(f1),
                    'matrice':[[int(tn),int(fp)],[int(fn),int(tp)]],'ordre_matrice':'réel [0,1] en lignes, prédit [0,1] en colonnes',
                    'faux_positifs':int(fp),'faux_negatifs':int(fn)}
            e3['horizons'][str(h)][name] = scores
        selected_pred = g.pm25_pred.gt(75)
        bad = g.loc[selected_pred.ne(g.reel.gt(75)),['emise_a','station','cible','horizon_h','reel','pm25_pred']].copy()
        bad['type_erreur'] = np.where(bad.pm25_pred.gt(75),'faux_positif','faux_negatif')
        mistakes.append(bad)
    pd.concat(mistakes).to_csv('outputs/rahil/erreurs_pics.csv',index=False)
    save_json('resultats/E3_detection_pics.json',e3)
    print('Sélection:',selected,flush=True)
    for h in HORIZONS:
        print(h,result['modeles'][selected[h]][str(h)]['test']['MAE'],result['intervalles'][str(h)],flush=True)


if __name__=='__main__':
    run()
