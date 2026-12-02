"""Comparaison appariée des anciennes et nouvelles prévisions, et E1/E5."""
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from rahil.models import metrics

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'tmp/avant_correction/projet31_rahil'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def paired_metrics(frame,old_col,new_col):
    truth=frame.reel_causal.to_numpy()
    a,b=frame[old_col].to_numpy(),frame[new_col].to_numpy()
    delta=np.abs(b-truth)-np.abs(a-truth)
    weeks=pd.to_datetime(frame.cible).dt.to_period('W').astype(str)
    blocks=pd.DataFrame({'week':weeks.to_numpy(),'delta':delta}).groupby('week').delta.agg(['sum','count'])
    rng=np.random.default_rng(42)
    draw=rng.integers(0,len(blocks),size=(2000,len(blocks)))
    boot=blocks['sum'].to_numpy()[draw].sum(axis=1)/blocks['count'].to_numpy()[draw].sum(axis=1)
    ma,mb=metrics(truth,a),metrics(truth,b)
    return {'avant':ma,'causal':mb,'delta_MAE':mb['MAE']-ma['MAE'],
        'delta_MAE_pct':100*(mb['MAE']/ma['MAE']-1),
        'IC95_delta_MAE_bootstrap_semaines':[float(v) for v in np.quantile(boot,[.025,.975])],
        'bootstrap':'2000 rééchantillonnages des blocs calendaires hebdomadaires; graine 42; comparaison appariée',
        'ecart_predictions_moyen':float(np.abs(b-a).mean()),
        'ecart_predictions_q95':float(np.quantile(np.abs(b-a),.95))}


def run():
    old=load(OLD/'resultats/E2_prevision.json');new=load(ROOT/'resultats/E2_prevision.json')
    a=pd.read_csv(OLD/'outputs/rahil/predictions_test.csv')
    b=pd.read_csv(ROOT/'outputs/rahil/predictions_test.csv')
    # Les clés temporelles doivent être identiques pour isoler les variations.
    keys=['emise_a','station','horizon_h','cible']
    joined=a.merge(b,on=keys,suffixes=('_avant','_causal'),validate='one_to_one')
    assert len(joined)==len(a)==len(b)
    result={'version':'causal_v2_2026-12-01',
        'protocole':'Mêmes partitions temporelles purgées, hyperparamètres et graines; modèles réentraînés et sélectionnés sur validation; comparaison commune sur les cibles mesurées dans les deux versions.',
        'avant_selection':old['selection'],'causal_selection':new['selection'],'horizons':{}}
    for h,g in joined.groupby('horizon_h'):
        common=g.loc[g.target_flag_avant.eq(0)&g.target_flag_causal.eq(0)].copy()
        np.testing.assert_allclose(common.reel_avant,common.reel_causal,atol=1e-10)
        result['horizons'][str(h)]={
            'tous_les_tests':{'avant':old['modeles'][old['selection'][str(h)]][str(h)]['test'],
                             'causal':new['modeles'][new['selection'][str(h)]][str(h)]['test']},
            'mesures_communes_modele_retenu':paired_metrics(common,'pm25_pred_avant','pm25_pred_causal'),
            'mesures_communes_par_modele':{n:paired_metrics(common,n+'_avant',n+'_causal') for n in ['Persistence','XGBoost','Prophet']},
            'couverture_intervalles':{'avant':old['intervalles'][str(h)]['couverture_test'],
                                     'causal':new['intervalles'][str(h)]['couverture_test']}}
    before=pd.read_csv(OLD/'data/reference_clean.csv',parse_dates=['timestamp'])
    after=pd.read_csv(ROOT/'data/reference_clean.csv',parse_dates=['timestamp'])
    assert list(before)==list(after) and before[['timestamp','station','split']].equals(after[['timestamp','station','split']])
    delta=(after.pm25-before.pm25).abs()
    result['donnees']={'lignes':len(after),'colonnes_ordre_split_inchanges':True,
        'part_pm25_completee_avant':float(before.pm25_flag.ne(0).mean()),
        'part_pm25_completee_causale':float(after.pm25_flag.ne(0).mean()),
        'pm25_valeurs_modifiees':int(delta.gt(1e-10).sum()),'pm25_ecart_absolu_moyen_global':float(delta.mean()),
        'temperature_min':float(after.temperature.min()),'dewpoint_min':float(after.dewpoint.min())}
    result['E1']={'initial_zineb':load(OLD/'resultats/E1_calibration.json'),
                  'causal':load(ROOT/'resultats/E1_calibration.json')}
    new_e5=ROOT/'resultats/E5_boucles.json'
    old_e5=OLD/'resultats/E5_boucles.json'
    if new_e5.exists() and old_e5.exists():
        result['E5']={'avant_agents_rahil':load(old_e5),'causal_agents_rahil':load(new_e5),
            'initial_zineb_agents_provisoires':load(ROOT/'resultats/historique/E5_boucles_avant_correction.json'),
            'mode_conseil':'Secours déterministe explicitement configuré pour isoler les boucles; aucun appel API',
            'periode':'2016-03-01 au 2017-02-28 18:00, pas de 6 h, 1460 cycles par configuration'}
    result['conclusion']='Comparer les écarts et leurs intervalles ci-dessous; aucune stabilité des conclusions n’est postulée avant les résultats.'
    Path('resultats/comparaison_correction_causale.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({h:v['mesures_communes_modele_retenu'] for h,v in result['horizons'].items()},ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    run()
