"""Preuves réelles : Ollama, relecture du Critique, porte humaine et redémarrage.

À lancer sur un poste où Ollama tourne (ollama serve ; ollama pull qwen2.5:1.5b).
Le fichier produit (resultats/validation_systeme_complet.json) contient les empreintes
des modèles utilisés : la preuve est liée à cette version exacte du projet."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import uuid
import pandas as pd
from agents.recommandeur import AgentRecommandeur
from projet31.systeme import SystemeComplet
from projet31.memoire import encode
from projet31.contrats import forecast_fiche


def version():
    import datetime, os, platform
    from forecasting.stockage import empreinte
    return {'genere_le':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
            'python':sys.version.split()[0],'systeme':platform.platform(),
            'ollama_modele':os.getenv('OLLAMA_MODEL','qwen2.5:1.5b'),
            'modeles_sha256':json.loads(Path('models/EMPREINTES.json').read_text(encoding='utf-8')),
            'superviseur_sha256':empreinte('superviseur.py'),'recommandeur_sha256':empreinte('agents/recommandeur.py')}


def ollama_disponible():
    import os, requests
    url=os.getenv('OLLAMA_URL','http://127.0.0.1:11434')
    try:
        requests.get(url+'/api/tags',timeout=5).raise_for_status()
    except Exception as err:
        raise SystemExit(f'Ollama ne répond pas sur {url} ({type(err).__name__}). Lancer « ollama serve » puis « ollama pull qwen2.5:1.5b ».')


def run():
    ollama_disponible()
    profil='validation-'+str(uuid.uuid4())
    Path('.audit/validation').mkdir(parents=True,exist_ok=True)
    path='.audit/validation/reprise.sqlite3'
    s=SystemeComplet(memoire=path,espace=profil,critique_llm=True,
        recommandeur=AgentRecommandeur(provider='ollama'),demander_validation=lambda c:None)
    e=s.cycle('2016-04-10 12:00',injecter_erreur_conseil=True)
    assert e['critique']['valide'] and 'LLM Ollama' in e['conseil']['auteur']
    assert e['critique']['relecture_llm'].startswith('LLM Ollama :'),e['critique']
    assert e['essais_conseil']>=2
    proof={'version':version(),'llm_reel':{'heure':str(e['heure']),'conseil':e['conseil'],'critique':e['critique'],'journal':e['journal']}}
    print('Recommandeur et Critique LLM réels : OK',flush=True)
    pred=pd.read_csv('outputs/forecasting/predictions_test.csv',usecols=['emise_a','horizon_h','pm25_pred'])
    hour=pred.loc[pred.horizon_h.eq(24)].groupby('emise_a').pm25_pred.median().idxmax()
    first=SystemeComplet(memoire=path,espace=profil+'-humain',source='calibre',
        recommandeur=AgentRecommandeur(provider='disabled'),demander_validation=lambda c:None)
    pending=first.cycle(hour)
    assert pending['statut']=='conseil en attente' and pending['conseil_publie'] is None
    ident=pending['cycle_id']
    second=SystemeComplet(memoire=path,espace=profil+'-humain',source='calibre',recommandeur=AgentRecommandeur(provider='disabled'))
    restored=second.memoire.charger_cycle(ident)
    assert restored['conseil_publie'] is None
    assert second.en_pause(ident), 'le graphe LangGraph devrait être en pause (interrupt)'
    done=second.valider_cycle(ident,True)
    assert done['statut']=='publié'
    proof['reprise_humaine']={'heure':str(hour),'cycle_id':ident,'niveau':pending['conseil']['niveau'],
        'avant':pending['statut'],'apres_redemarrage':restored['statut'],'pause_langgraph':'interrupt + SqliteSaver','apres_decision_explicite':done['statut'],
        'source_prevision':done['source_prevision'],'capteurs':len(done['capteurs'])}
    forecast_fiche(e['previsions']).to_csv('outputs/complet/forecast_utc.csv',index=False)
    Path('resultats/validation_systeme_complet.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2,default=encode),encoding='utf-8')
    print('Reprise humaine SQLite réelle : OK',flush=True)


if __name__=='__main__':run()
