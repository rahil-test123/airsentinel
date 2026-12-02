"""Compléments E1/E3/E4 et cinquième capteur : résultats distincts de la v2."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
import logging
import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import precision_recall_fscore_support,confusion_matrix
from xgboost import XGBRegressor
from agents.calibrateur import AgentCalibrateur,METHODES,scores
from rahil.features import supervised,partitions,build_features
from rahil.models import predict,metrics,prophet_frame,PROPHET_FEATURES
from projet31.contrats import mesures_fiche

logging.getLogger('cmdstanpy').setLevel(logging.WARNING)


def save(name,d):
    path=Path(name);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8')


def classification(y,p,seuil=15):
    a,b=np.asarray(y)>seuil,np.asarray(p)>seuil
    precision,recall,f1,_=precision_recall_fscore_support(a,b,average='binary',zero_division=0)
    return {'n':len(a),'seuil':seuil,'precision':float(precision),'rappel':float(recall),'F1':float(f1),
            'matrice':confusion_matrix(a,b,labels=[False,True]).tolist(),'prevalence':float(a.mean())}


def epa(raw,humidity):
    return np.maximum(0,.524*np.asarray(raw)-.0862*np.asarray(humidity)+5.75)


def cinquieme(ref):
    # Flux aléatoire séparé : les quatre séries initiales et leur graine 42 restent inchangées.
    r=ref.loc[ref.station.eq('Tiantan')].sort_values('timestamp').reset_index(drop=True)
    rng=np.random.default_rng(42)
    rh=(r.humidity/100).clip(0,.95)
    age=(r.timestamp-r.timestamp.min()).dt.days/365.25
    raw=r.pm25*1.20*(1+.05*rh**2/(1-rh))*(1+.012*age)
    raw=raw*rng.lognormal(0,.08,len(r))+2+rng.normal(0,2,len(r))
    raw=np.clip(raw,0,None);raw[rng.random(len(r))<.03]=np.nan
    return pd.DataFrame({'timestamp':r.timestamp,'sensor_id':'LC_Tiantan','sensor_type':'low_cost',
        'station_ref':'Tiantan','lat':39.887,'lon':116.408,'pm25_raw':np.round(raw,1),
        'temperature':r.temperature,'humidity':r.humidity,'split':r.split,'sim_fault':0})


def calibration():
    ref=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])
    lc=pd.read_csv('data/low_cost_raw.csv',parse_dates=['timestamp'])
    extra=cinquieme(ref)
    Path('data/complet').mkdir(parents=True,exist_ok=True)
    extra.to_csv('data/complet/cinquieme_capteur.csv',index=False)
    lc=pd.concat([lc,extra],ignore_index=True)
    p=lc.merge(ref[['timestamp','station','pm25']],left_on=['station_ref','timestamp'],right_on=['station','timestamp'],validate='many_to_one').drop(columns='station')
    p=p.sort_values(['sensor_id','timestamp']).reset_index(drop=True)
    a=AgentCalibrateur().entrainer(p)
    a.sauver('models/calibrateur_complet.joblib')
    test=p.loc[p.split.eq('test') & p.pm25_raw.notna() & p.sim_fault.eq(0)]
    result={}
    for method in METHODES:
        print('E1',method,flush=True)
        model=a if a.methode==method else AgentCalibrateur().entrainer(p,forcer_methode=method)
        pred=model.corriger(test,avec_recal=False)
        result[method]=scores(test.pm25.to_numpy(),pred.to_numpy())
    result['epa_barkjohn_2021_transfert']=scores(test.pm25.to_numpy(),epa(test.pm25_raw,test.humidity))
    p['pm25_cal']=a.corriger(p,avec_recal=False)
    p['reliability']=p.groupby('sensor_id',group_keys=False).apply(lambda g:
        (1-((g.pm25_cal-g.pm25).abs()/g.pm25.clip(lower=10)).rolling(48,min_periods=12).median()/.6).clip(0,1),include_groups=False).reset_index(level=0,drop=True).sort_index()
    p.to_csv('data/complet/low_cost_calibrated.csv',index=False)
    sample=mesures_fiche(ref.loc[ref.timestamp.between('2016-04-04','2016-04-10 23:00')],p.loc[p.timestamp.between('2016-04-04','2016-04-10 23:00')])
    sample.to_csv('data/sample.csv',index=False)
    save('resultats/E1_complet.json',{'capteurs':sorted(lc.sensor_id.unique()),'simulation':True,
        'periode':'2013-03-01 au 2017-02-28; apprentissage avant 2016-03-01',
        'selection':a.methode,'selection_validation':a.comparaison,'test_hors_pannes':result,'n_test':len(test),
        'epa':'max(0,0.524*PM_cf1 -0.0862*RH +5.75). Référence PurpleAir/USA; application exploratoire à capteurs simulés, non validation instrumentale.',
        'epa_source':'https://amt.copernicus.org/articles/14/4617/2021/',
        'epa_selection':'Hors sélection automatique : domaine instrumental non vérifié',
        'preservation':'Les quatre capteurs initiaux sont inchangés; cinquième flux séparé, graine 42.',
        'source_initiale_sha256':hashlib.sha256(Path('data/low_cost_raw.csv').read_bytes()).hexdigest()})
    print('E1 complet terminé',result,flush=True)


def journalier():
    ref=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])
    stations=sorted(ref.station.unique());d,x=supervised(ref,stations);m=partitions(d)
    modeles={'Persistence':{},'XGBoost':{},'Prophet':{}}
    results={};selected={};selected_models={};prediction_rows=[]
    for h in [24,48]:
        y=d[f'daily_mean_{h}']
        xgb=XGBRegressor(n_estimators=350,max_depth=5,learning_rate=.04,min_child_weight=20,
            subsample=.85,colsample_bytree=.9,reg_lambda=10,tree_method='hist',n_jobs=4,random_state=31)
        xgb.fit(x.loc[m['fit']],y.loc[m['fit']]);modeles['XGBoost'][h]=xgb
        modeles['Prophet'][h]={}
        for station in stations:
            mask=m['fit'] & d.station.eq(station)
            mod=Prophet(growth='flat',daily_seasonality=True,weekly_seasonality=True,yearly_seasonality=8,uncertainty_samples=0)
            for col in PROPHET_FEATURES:mod.add_regressor(col,prior_scale=.5)
            mod.fit(prophet_frame(d.loc[mask],x.loc[mask],y.loc[mask]),seed=31)
            modeles['Prophet'][h][station]=mod
            print('E3 journalier',h,station,flush=True)
        results[str(h)]={};predictions={}
        for name,models in modeles.items():
            scores_part={}
            for part in ['selection','test']:
                mask=m[part]
                p=x.loc[mask,'pm25_roll24_mean'].to_numpy() if name=='Persistence' else predict(name,models,h,d.loc[mask],x.loc[mask])
                scores_part[part]={**metrics(y.loc[mask],p),**classification(y.loc[mask],p)}
                predictions[name,part]=p
            results[str(h)][name]=scores_part
        winner=min(results[str(h)],key=lambda name:results[str(h)][name]['selection']['MAE'])
        selected[h]=winner;selected_models[h]=modeles[winner].get(h)
        g=d.loc[m['test'],['station','timestamp',f'daily_mean_{h}']].copy()
        g.columns=['station','emise_a','moyenne24_reelle'];g['horizon_h']=h
        for name in modeles:g[name]=predictions[name,'test']
        prediction_rows.append(g)
    joblib.dump({'selected':selected,'models':selected_models,'stations':stations,
        'cible':'Moyenne des 24 heures terminant à t+h','seuil':15,'features':x.columns.tolist()},'models/prevision_journaliere.joblib',compress=3)
    pd.concat(prediction_rows,ignore_index=True).to_csv('outputs/rahil/predictions_journalieres.csv',index=False)
    always={str(h):classification(d.loc[m['test'],f'daily_mean_{h}'],np.full(int(m['test'].sum()),16.)) for h in [24,48]}
    save('resultats/E3_seuil15_journalier.json',{'definition':'Moyenne des 24 heures terminant à t+h >15 µg/m³; modèles dédiés, pas conversion d’une prévision horaire',
        'protocole':'Même fit, sélection et test purgés que E2; modèle choisi sur MAE de sélection seulement',
        'seuil_interface_conserve':75,'selection':selected,'horizons':results,'reference_toujours_depassement':always,
        'limites':'Valeurs de référence complétées causalement incluses dans les cibles; seuil peu discriminant à Pékin; aucune qualification sanitaire individuelle.'})
    print('E3 journalier terminé',selected,flush=True)


def e4():
    ref=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])
    lc=pd.read_csv('data/complet/low_cost_calibrated.csv',parse_dates=['timestamp'])
    b=joblib.load('models/previsionniste.joblib');daily=joblib.load('models/prevision_journaliere.joblib')
    d,_=supervised(ref,b['stations']);mask=partitions(d)['test'] & d.station.isin(lc.station_ref.unique())
    series={};common=mask.copy()
    for source,col in [('brut','pm25_raw'),('calibre','pm25_cal')]:
        frame=ref.copy()
        mapped=lc.set_index(['station_ref','timestamp'])[col].reindex(pd.MultiIndex.from_frame(frame[['station','timestamp']])).to_numpy()
        subset=frame.station.isin(lc.station_ref.unique())
        frame.loc[subset,'pm25']=mapped[subset]
        frame.loc[subset,'pm25']=frame.loc[subset].groupby('station').pm25.ffill(limit=3)
        md,x=build_features(frame,b['stations']);series[source]=(md,x)
        common &= x.notna().all(axis=1)
    outputs={}
    for source,(md,x) in series.items():
        outputs[source]={}
        for h in [24,48]:
            hourly=predict(b['selected'][h],{h:b['models'][h]},h,md.loc[common],x.loc[common])
            name=daily['selected'][h]
            pred=x.loc[common,'pm25_roll24_mean'].to_numpy() if name=='Persistence' else predict(name,{h:daily['models'][h]},h,md.loc[common],x.loc[common])
            outputs[source][str(h)]={'horaire':{**metrics(d.loc[common,f'y_{h}'],hourly),**classification(d.loc[common,f'y_{h}'],hourly,75)},
                'journalier_15':{**metrics(d.loc[common,f'daily_mean_{h}'],pred),**classification(d.loc[common,f'daily_mean_{h}'],pred,15)}}
    save('resultats/E4_complet.json',{'statut':'Comparaison hors ligne exécutée et source calibre disponible dans SystemeComplet',
        'capteurs':sorted(lc.sensor_id.unique()),'origines_communes':int(common.sum()),'resultats':outputs,
        'protocole':'Substitution des séries PM2.5 des cinq stations voisines; météo de référence conservée; ffill maximal 3 h, origines communes aux deux bras; aucune sélection sur le test',
        'limites':['Capteurs simulés, pas de vérité indépendante au point du capteur','Transfert des modèles entraînés sur stations officielles','Repli officiel et exclusions de l’agent opérationnel absents de cette ablation isolée']})
    print('E4 complet terminé',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--etape',choices=['calibration','journalier','e4','tout'],default='tout');a=p.parse_args()
    if a.etape in ['calibration','tout']:calibration()
    if a.etape in ['journalier','tout']:journalier()
    if a.etape in ['e4','tout']:e4()
