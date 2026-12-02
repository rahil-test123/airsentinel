"""Assemble les résultats annuels achevés et leurs preuves, sans changer les agents."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.comparer_correction import run as compare
from scripts.rapports_causaux import quality_report,correction_report,technical_report
from scripts.rapport_rahil import pdf_report

ROOT=Path(__file__).resolve().parents[1]


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    for log in ['E5_avant.log','E5_causal_final.log']:
        assert (ROOT/'.audit/correction_20261201'/log).read_text(encoding='utf-8').rstrip().endswith('}'),log
    old=ROOT/'tmp/avant_correction/projet31_rahil'
    baseline=load(old/'resultats/E5_boucles.json');current=load(ROOT/'resultats/E5_boucles.json')
    assert all(m['cycles']==1460 for m in baseline.values())
    assert all(m['cycles']==1460 for m in current.values())
    shutil.copy2(old/'resultats/E5_boucles.json',ROOT/'resultats/historique/E5_agents_rahil_avant_correction.json')
    shutil.copy2(ROOT/'resultats/E5_boucles.json',ROOT/'resultats/E5_boucles_causales.json')
    wrapped={'version':'Agents de Rahil sur données causales v2; secours déterministe pour isoler les boucles',
        'periode':'2016-03-01 au 2017-02-28 18:00, pas de 6 h : année de test complète',
        'comparable_E5_initiale':False,'comparable_avant_correction_agents_rahil':True,
        'mode_conseil':'secours déterministe explicite, aucun appel API',
        'validation_humaine':'accord automatique de démonstration, sans opérateur réel',
        'durees':'exécutions sous charge concurrente; durées indicatives, pas un benchmark',
        'resultats':current}
    (ROOT/'resultats/E5_boucles_rahil.json').write_text(json.dumps(wrapped,ensure_ascii=False,indent=2),encoding='utf-8')
    for name in ['sans_boucles','avec_boucles']:
        shutil.copy2(old/f'outputs/E5_{name}/cycles.csv',ROOT/f'outputs/rahil/E5_avant_{name}.csv')
        legacy=ROOT/f'outputs/rahil/E5_{name}'
        if legacy.exists():
            (legacy/'VERSION_RESULTATS.txt').write_text('Version antérieure v1, semaine de décembre. Résultats annuels causaux courants : outputs/E5_'+name+'/ et resultats/E5_boucles_rahil.json. Conservé pour historique.\n',encoding='utf-8')
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    keys=['erreur_moyenne_valeurs_capteurs_publiees','conseils_faux_publies','redactions_par_cycle']
    labels=['MAE capteurs publiés (µg/m³)','Conseils faux publiés','Rédactions par cycle']
    for ax,key,label in zip(axes,keys,labels):
        vals=[current[n][key] for n in ['sans_boucles','avec_boucles']]
        ax.bar(['Sans boucles','Avec boucles'],vals,color=['#B8BDCB','#5457D6'])
        ax.set_title(label,fontsize=11)
        for i,v in enumerate(vals):ax.text(i,v,f'{v:g}',ha='center',va='bottom')
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('E5 causale v2 : 1460 cycles par configuration, conseils déterministes',fontsize=12)
    fig.tight_layout();fig.savefig(ROOT/'figures/9_E5_boucles.png',dpi=150,bbox_inches='tight');plt.close(fig)
    comparison=compare()
    comparison['E5']['durees_limite']='Charges concurrentes : comparer les décisions et erreurs, sans attribuer les différences de durée au nettoyage.'
    comparison['conclusion']={
        'selection_identique':comparison['avant_selection']==comparison['causal_selection'],
        'IC_delta_MAE_inclut_zero':{h:v['mesures_communes_modele_retenu']['IC95_delta_MAE_bootstrap_semaines'][0]<=0<=v['mesures_communes_modele_retenu']['IC95_delta_MAE_bootstrap_semaines'][1] for h,v in comparison['horizons'].items()},
        'texte':'Les performances de prévision et le choix des modèles sont stables sur ce test apparié. La causalité dégrade en revanche la complétion des trous courts; cette dégradation ne doit pas être masquée. Les résultats ne garantissent pas une stabilité sur toute période future.'}
    (ROOT/'resultats/comparaison_correction_causale.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2),encoding='utf-8')
    quality_report();correction_report()
    text=technical_report()
    (ROOT/'RAPPORT_TECHNIQUE_RAHIL.md').write_text(text,encoding='utf-8')
    pdf_report(text)
    print('Résultats annuels, comparaison et trois rapports finalisés',flush=True)


if __name__=='__main__':
    main()
