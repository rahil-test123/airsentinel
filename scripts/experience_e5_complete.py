"""Ablation annuelle sur les cinq capteurs, source calibrée et agents courants."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import pandas as pd
from agents.recommandeur import AgentRecommandeur
from projet31.systeme import SystemeComplet
from main import rejouer,injecter_derive


def run():
    result={}
    for name,loops in [('sans_boucles',False),('avec_boucles',True)]:
        print(name,flush=True)
        s=SystemeComplet(avec_boucles=loops,source='calibre',
            recommandeur=AgentRecommandeur(provider='disabled'),demander_validation=lambda c:True)
        injecter_derive(s)
        cycles,journal,duration=rejouer(s,'2016-03-01','2017-02-28 18:00',6,
            dossier='outputs/complet/E5_'+name,taux_erreur_conseil=.2,graine=1)
        decisions=pd.Series([j['decision'] for j in journal]).value_counts()
        result[name]={'cycles':len(cycles),'capteurs_simules':5,
            'erreur_capteurs_MAE':round(float(cycles.erreur_capteurs_moy.mean()),3),
            'conseils_faux_publies':int(cycles.conseil_faux_publie.fillna(False).sum()),
            'erreurs_conseil_injectees':int(cycles.erreur_injectee.sum()),
            'valeurs_capteurs_tres_fausses':int(cycles.valeurs_capteurs_tres_fausses.sum()),
            'redactions_par_cycle':float(cycles.redactions.mean()),
            'exclusions':int(decisions.get('exclusion',0)),'recalibrations':int(decisions.get('recalibration',0)),
            'reintegrations':int(decisions.get('réintégration',0)),
            'portes_validation_humaine_simulees':int(decisions.get('validation humaine',0)),
            'duree_s':duration}
        print(result[name],flush=True)
    out={'version':'AirSentinel complet; cinq capteurs simulés; source calibre',
         'protocole':'1460 cycles par bras; mêmes données, dérive +30% Wanliu et erreurs de conseil injectées (graine 1)',
         'validation_humaine':'Réponses True simulées pour E5 uniquement; interface manuelle et SQLite testées séparément',
         'llm':'Secours déterministe explicitement configuré pour isoler les boucles, relecture LLM désactivée',
         'limites':'Pas un test de qualité linguistique du LLM. Durées sous charge, non benchmark matériel.',
         'resultats':result}
    Path('resultats/E5_complet.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':run()
