"""Prévisionniste entraîné de Rahil, conforme au contrat LangGraph initial."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from rahil.features import HORIZONS,latest
from rahil.models import predict


class AgentPrevisionniste:
    nom = 'Prévisionniste (modèles sélectionnés en validation)'

    def __init__(self, chemin=None):
        path=Path(chemin) if chemin else Path(__file__).resolve().parents[1]/'models/previsionniste.joblib'
        self.modele=joblib.load(path)
        if self.modele.get('schema_version')!=1:
            raise ValueError('Version inconnue du bundle de prévision')
        selected=self.modele['selected']
        self.nom='Prévisionniste ('+', '.join(f'{h} h : {selected[h]}' for h in HORIZONS)+')'

    def run(self, etat):
        hour=pd.Timestamp(etat['heure'])
        if hour.tzinfo is not None:
            hour=hour.tz_convert('Asia/Shanghai').tz_localize(None)
        b=self.modele
        meta,x=latest(etat['fenetre_ref'],hour,b['stations'],b['features'])
        rows=[]
        for h in HORIZONS:
            p=predict(b['selected'][h],{h:b['models'][h]},h,meta,x)
            q=b['interval_radius'][h]
            low,high=np.clip(p-q,0,1000),np.clip(p+q,0,1000)
            for i,(_,station) in enumerate(meta.iterrows()):
                rows.append({'emise_a':hour,'station':station.station,'lat':float(station.lat),'lon':float(station.lon),
                    'horizon_h':h,'cible':hour+pd.Timedelta(hours=h),'pm25_pred':float(p[i]),
                    'pm25_low':float(low[i]),'pm25_high':float(high[i]),'peak':int(p[i]>75)})
        forecast=pd.DataFrame(rows)
        if len(forecast)!=24 or forecast.isna().any().any():
            raise ValueError('Prévisions non conformes au contrat')
        etat['previsions']=forecast
        etat.setdefault('journal',[]).append({'heure':str(hour),'agent':'Prévisionniste','decision':'prévision',
            'raison':f'12 stations × 2 horizons; {self.nom}; intervalle nominal 90 % calibré sur les résidus de février 2016; historique ≤72 h, UTC+8'})
        return etat
