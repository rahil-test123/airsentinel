"""Scénarios réels et journaux séparés, E5 sans écraser les résultats initiaux."""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from agents.recommandeur import AgentRecommandeur
from agents.regles import resume_previsions
from main import injecter_derive,rejouer
from superviseur import Superviseur


def save(path,value):
    Path(path).parent.mkdir(exist_ok=True,parents=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def run(e5_full=False,skip_e5=False):
    s=Superviseur(recommandeur=AgentRecommandeur(provider='disabled'),demander_validation=lambda c:None)
    results=[]
    scenarios=[('normal','2016-04-10 12:00',False),('rejet','2016-04-10 12:00',True),
        ('pollution_hivernale','2016-12-20 12:00',False),('panne','2016-06-02 12:00',False),
        ('bloque','2015-11-10 18:00',False),('hors_ligne','2016-09-06 12:00',False)]
    for name,h,error in scenarios:
        e=s.cycle(h,injecter_erreur_conseil=error)
        record={'scenario':name,'heure':h,'niveau':e['conseil']['niveau'],'statut':e['statut'],
            'critique':e['critique'],'exclus':e.get('capteurs_exclus',[]),'essais_conseil':e['essais_conseil'],
            'conseil':e['conseil'],'journal':e['journal'],
            'periode_apprentissage':pd.Timestamp(h)<pd.Timestamp('2016-03-01')}
        results.append(record)
        print(name,record['niveau'],record['statut'],record['exclus'],flush=True)
        if name=='normal':
            e['previsions'].to_csv('forecast.csv',index=False)
    # Mémoire conservée pendant la dérive, puis cycles contigus.
    injecter_derive(s)
    for h in ['2016-09-24 12:00','2016-09-28 12:00','2016-10-02 12:00','2016-10-06 12:00',
              '2016-10-06 18:00','2016-10-07 00:00']:
        e=s.cycle(h)
        results.append({'scenario':'vieillissement_cycles','heure':h,'niveau':e['conseil']['niveau'],
            'statut':e['statut'],'critique':e['critique'],'journal':e['journal']})
    # Test de la validation humaine dans le graphe complet, en trouvant une origine
    # réellement classée très élevée par le modèle sélectionné.
    p=pd.read_csv('outputs/rahil/predictions_test.csv')
    med=p.loc[p.horizon_h.eq(24)].groupby('emise_a').pm25_pred.median()
    high=med[med>=150]
    if len(high):
        h=high.index[0]
        for decision in [None,False,True]:
            s.demander_validation=lambda c,answer=decision:answer
            e=s.cycle(h)
            results.append({'scenario':'validation_humaine','decision_test':decision,'heure':h,
                'niveau':e['conseil']['niveau'],'statut':e['statut'],'validation':e.get('validation'),
                'conseil_publie':e.get('conseil_publie'),'journal':e['journal']})
    else:
        results.append({'scenario':'validation_humaine','limite':'Aucune médiane >=150 sur le test; porte testée séparément dans pytest.'})
    # Appel réel au LLM local; provenance explicite si indisponible.
    s.recommandeur=AgentRecommandeur(provider='ollama')
    s.demander_validation=lambda c:None
    e=s.cycle('2016-04-10 12:00',injecter_erreur_conseil=True)
    results.append({'scenario':'llm_local_reel','heure':str(e['heure']),'statut':e['statut'],
        'critique':e['critique'],'conseil':e['conseil'],'journal':e['journal']})
    save('resultats/integration_rahil.json',results)
    if skip_e5:
        return
    res={'version':'Agents réels de Rahil; Recommandeur en secours déterministe pour isoler le test des boucles',
         'periode':'année de test complète' if e5_full else '2016-12-01 au 2016-12-07 18:00 (évaluation partielle)',
         'comparable_E5_initiale':e5_full,'resultats':{}}
    for name,loops in [('sans_boucles',False),('avec_boucles',True)]:
        s=Superviseur(avec_boucles=loops,recommandeur=AgentRecommandeur(provider='disabled'),demander_validation=lambda c:True)
        injecter_derive(s)
        start,end=('2016-03-01','2017-02-28 18:00') if e5_full else ('2016-12-01','2016-12-07 18:00')
        cyc,journal,duration=rejouer(s,start,end,6,dossier=f'outputs/rahil/E5_{name}',taux_erreur_conseil=.2,graine=1)
        res['resultats'][name]={'cycles':len(cyc),'conseils_faux_publies':int(cyc.conseil_faux_publie.fillna(False).sum()),
            'erreurs_injectees':int(cyc.erreur_injectee.sum()),'redactions_par_cycle':float(cyc.redactions.mean()),
            'rejets':sum(j['decision'].startswith('rejet') for j in journal),'duree_s':duration,
            'validation_humaine':'accord automatique explicite pour cette expérience, sans opérateur réel'}
    save('resultats/E5_boucles_rahil.json',res)
    print(json.dumps(res,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--e5-full',action='store_true');parser.add_argument('--skip-e5',action='store_true');args=parser.parse_args()
    run(args.e5_full,args.skip_e5)
