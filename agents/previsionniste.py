"""Prévisionniste entraîné de Rahil, conforme au contrat LangGraph initial."""
from pathlib import Path
import joblib
from forecasting.stockage import charger
import numpy as np
import pandas as pd
from forecasting.features import HORIZONS,latest,latest_complet
from forecasting.models import predict
from forecasting.protocole import appliquer_intervalles
from forecasting import meteo_prevue


class FournisseurMeteo:
    """Outil du Prévisionniste : prévision météo émise à l'heure du cycle, pour +24 h et +48 h.
    En rejeu historique, il lit les prévisions simulées (data/meteo_prevue.parquet) ;
    en fonctionnement réel, il serait remplacé par l'appel au service Open-Meteo."""

    def __init__(self, chemin=None):
        self.chemin = Path(chemin) if chemin else Path(__file__).resolve().parents[1]/meteo_prevue.FICHIER
        self._table = None

    def prevision(self, heure):
        if self._table is None:
            t = meteo_prevue.charger(self.chemin)
            self._table = t.set_index('timestamp').sort_index()
        rows = self._table.loc[[pd.Timestamp(heure)]].reset_index() if pd.Timestamp(heure) in self._table.index else None
        if rows is None or rows[[c for h in HORIZONS for c in meteo_prevue.noms(h)]].isna().any().any():
            raise ValueError('Prévision météo indisponible pour cette heure')
        return {h: meteo_prevue.pour_horizon(rows, h) for h in HORIZONS}


class AgentPrevisionniste:
    nom = 'Prévisionniste (modèles sélectionnés en validation)'

    def __init__(self, chemin=None):
        path=Path(chemin) if chemin else Path(__file__).resolve().parents[1]/'models/previsionniste.joblib'
        self.modele=charger(path)
        if self.modele.get('schema_version') not in (1,2):
            raise ValueError('Version inconnue du bundle de prévision')
        self.meteo=FournisseurMeteo() if self.modele.get('schema_version')==2 else None
        selected=self.modele['selected']
        self.nom='Prévisionniste ('+', '.join(f'{h} h : {selected[h]}' for h in HORIZONS)+')'

    def run(self, etat):
        hour=pd.Timestamp(etat['heure'])
        if hour.tzinfo is not None:
            hour=hour.tz_convert('Asia/Shanghai').tz_localize(None)
        b=self.modele
        besoin_meteo=self.meteo is not None and 'XGBoost_meteo' in b['selected'].values()
        secours=False
        if besoin_meteo:
            try:
                prev=self.meteo.prevision(hour)
            except ValueError as err:
                if not b.get('secours'):
                    raise
                secours=True
                etat.setdefault('journal',[]).append({'heure':str(hour),'agent':'Prévisionniste','decision':'modèle de secours',
                    'raison':f'{err} : modèle {b["secours"]["nom"]} sans météo prévue, avec ses propres intervalles à 90 %'})
        if besoin_meteo and not secours:
            meta,x,complet=latest_complet(etat['fenetre_ref'],hour,b['stations'],b['features'],prev)
            etat.setdefault('journal',[]).append({'heure':str(hour),'agent':'Prévisionniste','decision':'prévision météo',
                'raison':'prévision météo émise à l’heure du cycle pour +24 h et +48 h (simulée en rejeu historique, Open-Meteo en direct)'})
        else:
            meta,x=latest(etat['fenetre_ref'],hour,b['stations'],b['features'])
        rows=[]
        for h in HORIZONS:
            if secours:
                nom=b['secours']['nom'];modele=b['secours']['models'][h];regle=b['secours']['interval'][h]
            else:
                nom=b['selected'][h];modele=b['models'][h];regle=b.get('interval',{}).get(h,b['interval_radius'][h])
            entree=complet[h][b['features_meteo'][h]] if nom=='XGBoost_meteo' else x
            p=predict(nom,{h:modele},h,meta,entree)
            low,high=appliquer_intervalles(p,regle)
            for i,(_,station) in enumerate(meta.iterrows()):
                rows.append({'emise_a':hour,'station':station.station,'lat':float(station.lat),'lon':float(station.lon),
                    'horizon_h':h,'cible':hour+pd.Timedelta(hours=h),'pm25_pred':float(p[i]),
                    'pm25_low':float(low[i]),'pm25_high':float(high[i]),'peak':int(p[i]>75)})
        forecast=pd.DataFrame(rows)
        if len(forecast)!=24 or forecast.isna().any().any():
            raise ValueError('Prévisions non conformes au contrat')
        etat['previsions']=forecast
        etat.setdefault('journal',[]).append({'heure':str(hour),'agent':'Prévisionniste','decision':'prévision',
            'raison':f'12 stations × 2 horizons; '+(f'secours {b["secours"]["nom"]} sans météo prévue' if secours else self.nom)+'; intervalle à 90 % '+('réglé par niveau prévu sur 5 saisons' if b.get('schema_version')==2 else 'calibré sur février 2016')+'; historique ≤72 h, UTC+8'})
        return etat
