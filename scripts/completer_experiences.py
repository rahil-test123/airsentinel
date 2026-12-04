"""Compléments E1/E3/E4 et cinquième capteur : résultats distincts de la v2."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
import logging
import joblib
from forecasting.stockage import charger, sauver, ecrire_provenance
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import precision_recall_fscore_support,confusion_matrix
from xgboost import XGBRegressor
from agents.calibrateur import AgentCalibrateur,METHODES,scores
from forecasting.features import supervised,partitions,build_features
from forecasting.models import predict,metrics,prophet_frame,PROPHET_FEATURES
from projet31.contrats import mesures_fiche
from nettoyage_donnees import erreur_capteur
from agents.calibrateur import variables,COLONNES,filtre_robuste,nouveau_modele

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
    age=(r.timestamp-r.timestamp.min()).dt.days/365.25
    # Même modèle physique indépendant que les quatre premiers capteurs (simulation v3).
    raw=erreur_capteur(r.pm25.to_numpy(),r.humidity.to_numpy(),r.temperature.to_numpy(),
                       kappa=.10,gamma=.96,beta_t=.002,gain=1.20)*(1+.012*age.to_numpy())
    raw=raw*rng.lognormal(0,.10,len(r))+2+rng.normal(0,2.5,len(r))
    raw=np.clip(raw,0,None);raw[rng.random(len(r))<.03]=np.nan
    return pd.DataFrame({'timestamp':r.timestamp,'sensor_id':'LC_Tiantan','sensor_type':'low_cost',
        'station_ref':'Tiantan','lat':39.887,'lon':116.408,'pm25_raw':np.round(raw,1),
        'temperature':r.temperature,'humidity':r.humidity,'split':r.split,'sim_fault':0})


def calibration():
    ref=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])
    lc=pd.read_csv('data/low_cost_raw.csv',parse_dates=['timestamp'])
    extra=cinquieme(ref)
    Path('data/complet').mkdir(parents=True,exist_ok=True)
    extra.to_csv('data/complet/cinquieme_capteur.csv',index=False,lineterminator='\r\n')
    lc=pd.concat([lc,extra],ignore_index=True)
    p=lc.merge(ref[['timestamp','station','pm25']],left_on=['station_ref','timestamp'],right_on=['station','timestamp'],validate='many_to_one').drop(columns='station')
    p=p.sort_values(['sensor_id','timestamp']).reset_index(drop=True)
    a=AgentCalibrateur().entrainer(p)
    a.sauver('models/calibrateur_complet.joblib')
    ecrire_provenance('models/calibrateur_complet_provenance.json','models/calibrateur_complet.joblib',
        ['data/reference_clean.csv','data/low_cost_raw.csv','data/complet/cinquieme_capteur.csv'],'scripts/completer_experiences.py',
        simulation='v3_modele_independant',methode_choisie=a.methode,erreur_max_apprise=a.erreur_max,bandes=a.bandes,
        commande='python scripts/completer_experiences.py --etape calibration')
    test=p.loc[p.split.eq('test') & p.pm25_raw.notna() & p.sim_fault.eq(0)]
    result={}
    for method in METHODES:
        print('E1',method,flush=True)
        model=a if a.methode==method else AgentCalibrateur().entrainer(p,forcer_methode=method)
        pred=model.corriger(test,avec_recal=False)
        result[method]=scores(test.pm25.to_numpy(),pred.to_numpy())
    result['epa_barkjohn_2021_transfert']=scores(test.pm25.to_numpy(),epa(test.pm25_raw,test.humidity))
    # Transfert à un capteur jamais vu : modèle commun appris sur les AUTRES capteurs seulement
    # (aucune co-localisation du capteur testé). Mesure la généralisation, pas l'ajustement.
    transfert={}
    for methode in ['lineaire_humidite','polynomiale_humidite','xgboost']:
        transfert[methode]={}
        for cid in sorted(p.sensor_id.unique()):
            app=p.loc[p.split.eq('train') & p.pm25_raw.notna() & p.sensor_id.ne(cid)]
            app=pd.concat([filtre_robuste(g) for _,g in app.groupby('sensor_id')])
            mod=nouveau_modele(methode).fit(variables(app)[COLONNES[methode]],app.pm25)
            t=test.loc[test.sensor_id.eq(cid)]
            transfert[methode][cid]=scores(t.pm25.to_numpy(),np.clip(mod.predict(variables(t)[COLONNES[methode]]),0,None))
        transfert[methode]['moyenne_MAE']=float(np.mean([v['MAE'] for k,v in transfert[methode].items() if k!='moyenne_MAE']))
    p['pm25_cal']=a.corriger(p,avec_recal=False)
    p['reliability']=p.groupby('sensor_id',group_keys=False).apply(lambda g:
        (1-((g.pm25_cal-g.pm25).abs()/g.pm25.clip(lower=10)).rolling(48,min_periods=12).median()/a.erreur_max).clip(0,1),include_groups=False).reset_index(level=0,drop=True).sort_index()
    p.to_csv('data/complet/low_cost_calibrated.csv',index=False,lineterminator='\r\n')
    sample=mesures_fiche(ref.loc[ref.timestamp.between('2016-04-04','2016-04-10 23:00')],p.loc[p.timestamp.between('2016-04-04','2016-04-10 23:00')])
    sample.to_csv('data/sample.csv',index=False)
    save('resultats/E1_complet.json',{'capteurs':sorted(lc.sensor_id.unique()),'simulation':True,
        'periode':'2013-03-01 au 2017-02-28; apprentissage avant 2016-03-01',
        'selection':a.methode,'selection_validation':a.comparaison,'test_hors_pannes':result,'n_test':len(test),
        'transfert_capteur_jamais_vu':transfert,
        'simulation_version':'v3 : modèle d’erreur physique indépendant de la forme apprise par le Calibrateur (humidité au-delà de 35 %, réponse sous-linéaire, température)',
        'epa':'max(0,0.524*PM_cf1 -0.0862*RH +5.75). Référence PurpleAir/USA; application exploratoire à capteurs simulés, non validation instrumentale.',
        'epa_source':'https://amt.copernicus.org/articles/14/4617/2021/',
        'epa_selection':'Hors sélection automatique : domaine instrumental non vérifié',
        'preservation':'Les quatre capteurs initiaux sont inchangés; cinquième flux séparé, graine 42.',
        'source_initiale_sha256':hashlib.sha256(Path('data/low_cost_raw.csv').read_bytes()).hexdigest()})
    print('E1 complet terminé',result,flush=True)


def journalier():
    """E3 au seuil 15 sur la moyenne des 24 h terminant à t+h : modèles dédiés, même protocole v3
    (5 saisons pour choisir, ré-entraînement final, test unique)."""
    from entrainer_previsionniste import CANDIDATS,ajuster,prevoir
    from forecasting.features import features_meteo
    from forecasting import meteo_prevue
    from forecasting.models import classification_complete
    from forecasting.protocole import masques_plis,masque_final
    ref=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])
    prev=meteo_prevue.charger()
    stations=sorted(ref.station.unique());d,x=supervised(ref,stations)
    xm={h:features_meteo(d,x,meteo_prevue.pour_horizon(prev,h)) for h in [24,48]}
    valide=d.complete & xm[24].notna().all(axis=1) & xm[48].notna().all(axis=1)
    test=partitions(d)['test'] & valide;plis=masques_plis(d,valide);final=masque_final(d,valide)
    results={};selected={};selected_models={};prediction_rows=[]
    for h in [24,48]:
        cible=f'daily_mean_{h}';y_test=d.loc[test,cible].to_numpy()
        scores={n:[] for n in CANDIDATS}
        for nom_pli,fit,ev in plis:
            for n in CANDIDATS:
                mod=ajuster(n,h,fit,d,x,xm,stations,cible=cible)
                scores[n].append(metrics(d.loc[ev,cible],prevoir(n,h,mod,ev,d,x,xm,journalier=True))['MAE'])
                print('E3 journalier',h,nom_pli,n,round(scores[n][-1],2),flush=True)
        winner=min(CANDIDATS,key=lambda n:np.mean(scores[n]));selected[h]=winner
        results[str(h)]={};g=d.loc[test,['station','timestamp',cible]].copy()
        g.columns=['station','emise_a','moyenne24_reelle'];g['horizon_h']=h
        for n in CANDIDATS:
            mod=ajuster(n,h,final,d,x,xm,stations,cible=cible)
            if n==winner:selected_models[h]=mod
            p=prevoir(n,h,mod,test,d,x,xm,journalier=True);g[n]=p
            results[str(h)][n]={'selection':{'MAE_moyenne_saisons':float(np.mean(scores[n])),'MAE_par_saison':scores[n]},
                                'test':{**metrics(y_test,p),**classification_complete(y_test,p,15)}}
        results[str(h)]['Toujours_depassement']={'test':classification_complete(y_test,np.full(len(y_test),16.),15)}
        prediction_rows.append(g)
    sauver({'selected':selected,'models':selected_models,'stations':stations,
        'cible':'Moyenne des 24 heures terminant à t+h','seuil':15,'features':x.columns.tolist(),
        'features_meteo':{h:xm[h].columns.tolist() for h in [24,48]}},'models/prevision_journaliere.joblib')
    pd.concat(prediction_rows,ignore_index=True).to_csv('outputs/forecasting/predictions_journalieres.csv',index=False)
    save('resultats/E3_seuil15_journalier.json',{'definition':'Moyenne des 24 heures terminant à t+h >15 µg/m³; modèles dédiés, pas conversion d’une prévision horaire',
        'protocole':'Protocole v3 : sélection sur 5 saisons à origine glissante, ré-entraînement final, test unique',
        'mesures':'Le F1 seul est trompeur ici (environ 88 % des cibles dépassent 15) : voir exactitude équilibrée, MCC et ROC-AUC, comparés à la règle « toujours dépassement » (MCC 0, exactitude équilibrée 0,5)',
        'seuil_interface_conserve':75,'selection':selected,'horizons':results,
        'limites':'Valeurs de référence complétées causalement incluses dans les cibles; seuil peu discriminant à Pékin; aucune qualification sanitaire individuelle.'})
    print('E3 journalier terminé',selected,flush=True)


def e4():
    """E4 : prévision quand l'historique des 5 stations voisines vient des capteurs bas coût,
    bruts ou calibrés (la référence officielle est donnée pour comparaison)."""
    from forecasting.features import features_meteo
    from forecasting import meteo_prevue
    from forecasting.models import classification_complete
    ref=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])
    lc=pd.read_csv('data/complet/low_cost_calibrated.csv',parse_dates=['timestamp'])
    prev=meteo_prevue.charger()
    b=charger('models/previsionniste.joblib');daily=charger('models/prevision_journaliere.joblib')
    d,_=supervised(ref,b['stations']);mask=partitions(d)['test'] & d.station.isin(lc.station_ref.unique())
    series={};common=mask.copy()
    for source,col in [('reference',None),('brut','pm25_raw'),('calibre','pm25_cal')]:
        frame=ref.copy()
        if col:
            mapped=lc.set_index(['station_ref','timestamp'])[col].reindex(pd.MultiIndex.from_frame(frame[['station','timestamp']])).to_numpy()
            subset=frame.station.isin(lc.station_ref.unique())
            frame.loc[subset,'pm25']=mapped[subset]
            frame.loc[subset,'pm25']=frame.loc[subset].groupby('station').pm25.ffill(limit=3)
        md,x=build_features(frame,b['stations'])
        xm={h:features_meteo(md,x,meteo_prevue.pour_horizon(prev,h)) for h in [24,48]}
        series[source]=(md,x,xm)
        common &= x.notna().all(axis=1) & xm[24].notna().all(axis=1) & xm[48].notna().all(axis=1)
    def entree(name,x,xm,h,features):
        return xm[h][features] if name=='XGBoost_meteo' else x
    outputs={}
    for source,(md,x,xm) in series.items():
        outputs[source]={}
        for h in [24,48]:
            name=b['selected'][h]
            hourly=predict(name,{h:b['models'][h]},h,md.loc[common],entree(name,x,xm,h,b['features_meteo'][h]).loc[common])
            dn=daily['selected'][h]
            pred=x.loc[common,'pm25_roll24_mean'].to_numpy() if dn=='Persistence' else predict(dn,{h:daily['models'][h]},h,md.loc[common],entree(dn,x,xm,h,daily['features_meteo'][h]).loc[common])
            outputs[source][str(h)]={'horaire':{**metrics(d.loc[common,f'y_{h}'],hourly),**classification_complete(d.loc[common,f'y_{h}'],hourly,75)},
                'journalier_15':{**metrics(d.loc[common,f'daily_mean_{h}'],pred),**classification_complete(d.loc[common,f'daily_mean_{h}'],pred,15)}}
    save('resultats/E4_complet.json',{'statut':'Comparaison hors ligne exécutée et source calibre disponible dans SystemeComplet',
        'capteurs':sorted(lc.sensor_id.unique()),'origines_communes':int(common.sum()),'resultats':outputs,
        'protocole':'Substitution des séries PM2.5 des cinq stations voisines par les capteurs (bruts ou calibrés); stations officielles en référence; météo et prévision météo identiques; ffill maximal 3 h; origines communes aux trois bras; aucune sélection sur le test',
        'limites':['Capteurs simulés, pas de vérité indépendante au point du capteur','Transfert des modèles entraînés sur stations officielles','Repli officiel et exclusions de l’agent opérationnel absents de cette ablation isolée']})
    print('E4 complet terminé',{s:{h:round(v['horaire']['MAE'],2) for h,v in o.items()} for s,o in outputs.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--etape',choices=['calibration','journalier','e4','tout'],default='tout');a=p.parse_args()
    if a.etape in ['calibration','tout']:calibration()
    if a.etape in ['journalier','tout']:journalier()
    if a.etape in ['e4','tout']:e4()
