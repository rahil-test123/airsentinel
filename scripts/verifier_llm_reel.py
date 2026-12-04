"""Vérifie Ollama réellement, y compris rejet et réécriture, sans appel payant."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agents.recommandeur import AgentRecommandeur
from superviseur import Superviseur


def run():
    sup=Superviseur(recommandeur=AgentRecommandeur(provider='ollama'),demander_validation=lambda c:None)
    e=sup.cycle('2016-04-10 12:00',injecter_erreur_conseil=True)
    row={'scenario':'llm_local_reel','heure':str(e['heure']),'statut':e['statut'],'critique':e['critique'],
         'conseil':e['conseil'],'journal':e['journal']}
    Path('resultats/validation_llm_individuelle.json').write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
    path=Path('resultats/integration_forecasting.json')
    results=json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    results=[r for r in results if r['scenario']!='llm_local_reel']+[row]
    path.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(row,ensure_ascii=False,indent=2))
    assert e['critique']['valide']
    assert 'LLM Ollama' in e['conseil']['auteur'],'Le test réel a utilisé le secours, voir son journal'
    assert e['essais_conseil']>=2


if __name__=='__main__':
    run()
