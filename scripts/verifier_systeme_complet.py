"""Preuves réelles : Ollama, relecture du Critique, porte humaine et redémarrage."""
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


def run():
    profil='validation-'+str(uuid.uuid4())
    path='.audit/finalisation_20261202/reprise.sqlite3'
    s=SystemeComplet(memoire=path,espace=profil,critique_llm=True,
        recommandeur=AgentRecommandeur(provider='ollama'),demander_validation=lambda c:None)
    e=s.cycle('2016-04-10 12:00',injecter_erreur_conseil=True)
    assert e['critique']['valide'] and 'LLM Ollama' in e['conseil']['auteur']
    assert e['critique']['relecture_llm'].startswith('LLM Ollama :'),e['critique']
    assert e['essais_conseil']>=2
    proof={'llm_reel':{'heure':str(e['heure']),'conseil':e['conseil'],'critique':e['critique'],'journal':e['journal']}}
    print('Recommandeur et Critique LLM réels : OK',flush=True)
    pred=pd.read_csv('outputs/rahil/predictions_test.csv',usecols=['emise_a','horizon_h','pm25_pred'])
    hour=pred.loc[pred.horizon_h.eq(24)].groupby('emise_a').pm25_pred.median().idxmax()
    first=SystemeComplet(memoire=path,espace=profil+'-humain',source='calibre',
        recommandeur=AgentRecommandeur(provider='disabled'),demander_validation=lambda c:None)
    pending=first.cycle(hour)
    assert pending['statut']=='conseil en attente' and pending['conseil_publie'] is None
    ident=pending['cycle_id']
    second=SystemeComplet(memoire=path,espace=profil+'-humain',source='calibre',recommandeur=AgentRecommandeur(provider='disabled'))
    restored=second.memoire.charger_cycle(ident)
    assert restored['conseil_publie'] is None
    done=second.valider_cycle(ident,True)
    assert done['statut']=='publié'
    proof['reprise_humaine']={'heure':str(hour),'cycle_id':ident,'niveau':pending['conseil']['niveau'],
        'avant':pending['statut'],'apres_redemarrage':restored['statut'],'apres_decision_explicite':done['statut'],
        'source_prevision':done['source_prevision'],'capteurs':len(done['capteurs'])}
    forecast_fiche(e['previsions']).to_csv('outputs/complet/forecast_utc.csv',index=False)
    Path('resultats/validation_systeme_complet.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2,default=encode),encoding='utf-8')
    print('Reprise humaine SQLite réelle : OK',flush=True)


if __name__=='__main__':run()
