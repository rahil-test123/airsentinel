"""Point d'entrée complet : historique, SQLite, fusion et validation persistante."""
import argparse
import json
from pathlib import Path
from projet31.systeme import SystemeComplet
from projet31.contrats import forecast_fiche
from main import afficher


if __name__=='__main__':
    p=argparse.ArgumentParser(description='AirSentinel — système multi-agents')
    p.add_argument('--heure',default='2016-04-10 12:00')
    p.add_argument('--source',choices=['reference','calibre'],default='reference')
    p.add_argument('--profil',default='terminal')
    p.add_argument('--critique-llm',action='store_true')
    p.add_argument('--erreur-conseil',action='store_true')
    p.add_argument('--reprendre',help='Identifiant du cycle en attente')
    p.add_argument('--decision',choices=['valider','refuser'])
    a=p.parse_args()
    if a.reprendre and not a.decision:p.error('--decision requise pour reprendre')
    s=SystemeComplet(memoire='runtime/memoire.sqlite3',espace=a.profil,source=a.source,
        critique_llm=a.critique_llm,demander_validation=lambda c:None)
    try:
        e=s.valider_cycle(a.reprendre,a.decision=='valider') if a.reprendre else s.cycle(a.heure,injecter_erreur_conseil=a.erreur_conseil)
    except ValueError as err:
        raise SystemExit(f'Décision impossible : {err}')
    afficher(e)
    Path('outputs/complet').mkdir(parents=True,exist_ok=True)
    forecast_fiche(e['previsions']).to_csv('outputs/complet/forecast_utc.csv',index=False)
    print('Cycle SQLite :',e['cycle_id'])
    if e['statut']=='conseil en attente':
        print('Reprise : python lancer_systeme.py --profil',a.profil,'--reprendre',e['cycle_id'],'--decision valider')
