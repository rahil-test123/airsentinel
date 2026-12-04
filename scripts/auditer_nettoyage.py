"""Causalité réelle et comparaison appariée de complétion sur valeurs cachées."""
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import nettoyage_donnees as causal
from forecasting.models import metrics

ROOT=Path(__file__).resolve().parents[1]


def legacy_module():
    path=ROOT/'tmp/archives/donnees/projet31_donnees/nettoyage_donnees.py'
    spec=importlib.util.spec_from_file_location('nettoyage_initial_zineb',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def clean(d):
    return causal.enrichir(causal.completer(causal.retirer_aberrants(d.copy())))


def run():
    old=legacy_module()
    raw=causal.charger('PRSA_Data_20130301-20170228')
    text=Path('nettoyage_donnees.py').read_text(encoding='utf-8')
    forbidden={s:s in text for s in ['center=True','interpolate','bfill']}
    assert not any(forbidden.values()),forbidden
    assert inspect.getsource(causal.simuler_bas_cout)==inspect.getsource(old.simuler_bas_cout)
    assert causal.CAPTEURS==old.CAPTEURS and causal.SEED==old.SEED==42
    reference=clean(raw)
    tests=[]
    for cut in [pd.Timestamp('2013-03-04 12:00'),pd.Timestamp('2016-03-01 00:00')]:
        prefix=clean(raw.loc[raw.timestamp.le(cut)])
        a=reference.loc[reference.timestamp.le(cut)].reset_index(drop=True)
        assert_frame_equal(a,prefix.reset_index(drop=True))
        tests.append({'coupure':str(cut),'lignes_comparees':len(a),'identique':True})
        print('Préfixe vérifié',cut,len(a),flush=True)
    cut=pd.Timestamp('2015-12-01')
    changed=raw.copy();future=changed.timestamp.gt(cut)
    changed.loc[future,causal.POLLUANTS+causal.METEO]=10000.
    changed.loc[future,'wind_dir']='S'
    modified=clean(changed)
    assert_frame_equal(reference.loc[reference.timestamp.le(cut)].reset_index(drop=True),
                       modified.loc[modified.timestamp.le(cut)].reset_index(drop=True))
    print('Perturbation du futur sans effet sur le passé : OK',flush=True)
    # Même entrée et mêmes trous pour comparer exclusivement la complétion.
    # L'entrée commune est préparée par le filtre causal uniquement. Le filtre
    # initial sert seulement à choisir des cibles de comparaison communes.
    past_valid=causal.retirer_aberrants(raw.copy())
    old_valid=old.retirer_aberrants(raw.copy())
    base=past_valid[['station','timestamp','pm25']].copy()
    eligible=base.copy()
    eligible.loc[old_valid.pm25.isna(),'pm25']=np.nan
    wide=base.pivot(index='timestamp',columns='station',values='pm25')
    eligible_wide=eligible.pivot(index='timestamp',columns='station',values='pm25')
    rng=np.random.default_rng(42);results={};all_rows=[]
    for hours in [2,24]:
        hidden=pd.DataFrame(False,index=wide.index,columns=wide.columns)
        for station in wide.columns:
            count=0
            for attempt in range(10000):
                start=int(rng.integers(wide.index.searchsorted('2016-03-01'),len(wide)-hours+1))
                ok=eligible_wide[station].iloc[start:start+hours].notna().all()
                free=not hidden[station].iloc[max(0,start-1):min(len(wide),start+hours+1)].any()
                if ok and free:
                    hidden.iloc[start:start+hours,hidden.columns.get_loc(station)]=True
                    count+=1
                if count==24:
                    break
            assert count==24,(hours,station)
        masked=base.copy()
        hidden_long=causal.vers_long(hidden,base).astype(bool)
        masked.loc[hidden_long,'pm25']=np.nan
        truth=base.loc[hidden_long,'pm25'].to_numpy()
        measured=base.loc[hidden_long,['station','timestamp','pm25']].rename(columns={'pm25':'mesure'}).copy()
        measured['duree_trou_h']=hours
        result={'heures_cachees':int(hidden_long.sum()),'trous':288,'methodes':{}}
        for label,module in [('ancienne',old),('causale',causal)]:
            t=time.perf_counter()
            filled=module.completer_serie(masked.copy(),'pm25',flag=True)
            pred=filled.loc[hidden_long,'pm25'].to_numpy(dtype=float)
            assert np.isfinite(pred).all()
            score=metrics(truth,pred);score['temps_s']=time.perf_counter()-t
            score['par_station']={s:metrics(truth[measured.station.eq(s)],pred[measured.station.eq(s)]) for s in wide.columns}
            result['methodes'][label]=score
            measured[label]=pred
        results[str(hours)]=result;all_rows.append(measured)
        print('Complétion',hours,{k:round(v['MAE'],3) for k,v in result['methodes'].items()},flush=True)
    out={'version':causal.VERSION_NETTOYAGE,'source':'12 CSV UCI originaux, dossier PRSA_Data_20130301-20170228',
        'recherche_interdits':forbidden,'comparaison_prefixes':tests,'perturbation_future_identique':True,
        'simulation_inchangee':True,'graine_simulation':42,
        'protocole_completion':'24 trous par station et par durée, 12 stations, graine 42; observations test réellement mesurées, acceptées par les deux filtres; entrée commune préparée uniquement par le filtre causal; mêmes trous pour les deux méthodes, masquage avant estimation des paramètres de complétion.',
        'limite_completion':'Test de la complétion uniquement. Les anciens chiffres 7.4 et 12.9 proviennent d’un protocole initial non fourni et restent indicatifs; la comparaison appariée exécutée ici est celle à retenir.',
        'anciens_chiffres_rapport':{'2h':{'MAE':7.4,'R2':.98},'24h':{'MAE':12.9,'R2':.89}},
        'completion':results}
    Path('resultats/audit_nettoyage_causal.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.concat(all_rows).to_csv('outputs/forecasting/completion_masquee_appariee.csv',index=False)
    return out


if __name__=='__main__':
    run()
