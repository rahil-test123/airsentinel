"""E4 hors ligne : substitution explicite de la série PM2.5, sans modifier le graphe."""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from rahil.features import build_features,supervised,partitions
from rahil.models import predict,metrics


def run():
    b=joblib.load('models/previsionniste.joblib')
    ref=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])
    lc=pd.read_csv('data/low_cost_calibrated.csv',parse_dates=['timestamp'])
    meta,_=supervised(ref,b['stations']);mask=partitions(meta)['test']
    stations=sorted(lc.station_ref.unique())
    outputs={};data={}
    for source,col in [('brut','pm25_raw'),('calibre','pm25_cal')]:
        # Série expérimentale isolée; ni la référence ni le CSV calibré ne sont écrits.
        d=ref.copy()
        values=lc.set_index(['station_ref','timestamp'])[col]
        idx=pd.MultiIndex.from_frame(d[['station','timestamp']])
        mapped=values.reindex(idx).to_numpy()
        subset=d.station.isin(stations)
        # Imputation strictement causale pour les pertes du capteur : ffill <=3 h.
        # Les autres trous ne sont pas évalués; mêmes origines dans les deux bras.
        d.loc[subset,'pm25']=mapped[subset]
        d.loc[subset,'pm25']=d.loc[subset].groupby('station').pm25.ffill(limit=3)
        md,x=build_features(d,b['stations'])
        data[source]=(md,x)
    common=mask & meta.station.isin(stations)
    for md,x in data.values():
        common &= x.notna().all(axis=1)
    for source,(md,x) in data.items():
        outputs[source]={}
        for h in [24,48]:
            name=b['selected'][h]
            models={h:b['models'][h]}
            p=predict(name,models,h,md.loc[common],x.loc[common])
            outputs[source][str(h)]={'modele':name,**metrics(meta.loc[common,f'y_{h}'],p),
                'par_station':{s:metrics(meta.loc[common & meta.station.eq(s),f'y_{h}'],p[meta.loc[common].station.eq(s)]) for s in stations}}
    provenance_path=Path('models/calibrateur_provenance.json')
    provenance=json.loads(provenance_path.read_text(encoding='utf-8')) if provenance_path.exists() else {}
    artifact_hash=hashlib.sha256(Path('models/calibrateur.joblib').read_bytes()).hexdigest()
    provenance_ok=provenance.get('calibrateur_sha256')==artifact_hash
    result={'statut':'expérience hors ligne exécutée; proposition d’extension en attente de validation avec Zineb',
        'hypothese':'Remplacer uniquement la série PM2.5 des quatre stations voisines par le capteur brut ou calibré, conserver météo et coordonnées officielles; toutes les variables PM2.5 historiques sont recalculées.',
        'stations':stations,'n_origines_communes':int(common.sum()),'resultats':outputs,
        'limites':['Transfert d’un modèle entraîné sur référence vers un capteur simulé : décalage de distribution.',
                  'Évaluation sur la station voisine, pas une vérité au point exact du capteur.',
                  'Pas de fiabilité comme entrée : cette colonne est calculée avec la référence.',
                  'Calibrateur initial entraîné sur split=train, puis réentraîné sur tout train selon son code; aucun réentraînement exécuté ici.',
                  'Le modèle de calibration a été régénéré avec le script original; provenance externe liée par empreinte SHA256.' if provenance_ok else 'Provenance complète du modèle de calibration non disponible.'],
        'audit_calibration':{'code':'agents/calibrateur.py::entrainer, filtre split=train avant sélection et réentraînement',
                            'preuve_binaire':'Exécution tracée du script original, dates train/test et empreintes données/modèle enregistrées' if provenance_ok else 'Métadonnées absentes',
                            'provenance_verifiee':provenance_ok,'provenance':provenance,
                            'sha256':artifact_hash},
        'contrat_propose':{'etat_actuel':'fenetre_ref uniquement, inchangé',
            'extension_non_appliquee':'Source facultative fenetre_pm25_capteurs avec sensor_id, station_ref, timestamp, pm25_source, source, fiabilite et provenance. Fusion après décision du Calibrateur, fallback officiel explicite et version de contrat.'}}
    Path('resultats/E4_preparation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(outputs,ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    run()
