"""Connecteurs HTTPS OpenAQ v3 et Open-Meteo, heures UTC et provenance explicite."""
import json
import math
import os
from pathlib import Path
import sqlite3
import time
import pandas as pd
import requests
from dotenv import load_dotenv


class ErreurCollecte(RuntimeError):
    pass


def obtenir(url, params=None, headers=None, session=None):
    client = session or requests
    for tentative in range(3):
        try:
            r = client.get(url,params=params,headers=headers,timeout=(10,35))
        except requests.RequestException:
            if tentative==2:
                raise ErreurCollecte('Connexion à la source impossible; aucune donnée simulée substituée') from None
            time.sleep(1+tentative)
            continue
        if r.status_code in (401,403):
            raise ErreurCollecte('Accès refusé : vérifier la clé et les droits de la source')
        if r.status_code==429 or r.status_code>=500:
            if tentative==2:
                raise ErreurCollecte(f'Source indisponible ou quota atteint (HTTP {r.status_code})')
            time.sleep(min(5,max(1,int(r.headers.get('Retry-After','2')))))
            continue
        try:
            r.raise_for_status()
            return r.json()
        except (requests.RequestException,ValueError):
            raise ErreurCollecte(f'Réponse inexploitable (HTTP {r.status_code})') from None


class OpenAQ:
    URL = 'https://api.openaq.org/v3'

    def __init__(self,cle=None,session=None):
        load_dotenv()
        self.cle = cle or os.getenv('OPENAQ_API_KEY')
        self.session = session
        if not self.cle:
            raise ErreurCollecte('OPENAQ_API_KEY manquante dans .env; créer un compte sur explore.openaq.org')

    def lire(self,route,**params):
        if not route.startswith('/') or '?' in route:
            raise ValueError('Route invalide')
        return obtenir(self.URL+route,params,{'X-API-Key':self.cle},self.session)

    def stations(self,latitude=39.98,longitude=116.40,rayon=25000):
        if not 0<rayon<=25000:
            raise ValueError('Le rayon doit être compris entre 1 et 25000 m')
        return self.lire('/locations',coordinates=f'{latitude},{longitude}',radius=rayon,limit=100)

    def heures(self,sensor_id,debut,fin):
        debut,fin=pd.Timestamp(debut),pd.Timestamp(fin)
        if debut.tzinfo is None or fin.tzinfo is None:
            raise ValueError('Bornes UTC explicites requises')
        if fin<debut:
            raise ValueError('Intervalle inversé')
        rows=[];page=1
        while page<=10000:
            body=self.lire(f'/sensors/{int(sensor_id)}/hours',datetime_from=debut.isoformat(),datetime_to=fin.isoformat(),limit=1000,page=page)
            part=body.get('results',[])
            rows.extend(part)
            if len(part)<1000:
                break
            page+=1
            time.sleep(1.05)
        else:
            raise ErreurCollecte('Pagination excessive : réduire la période')
        return normaliser_openaq(rows,sensor_id,debut,fin)


def normaliser_openaq(rows,sensor_id,debut,fin):
    records=[]
    for row in rows:
        p=row.get('parameter',{})
        if p.get('name')!='pm25':
            continue
        unit=p.get('units','').replace('μ','µ')
        if unit not in {'µg/m³','µg/m3','ug/m3'}:
            raise ErreurCollecte('Concentration PM2.5 en µg/m³ requise; un AQI ne convient pas')
        period=row.get('period',{})
        # datetimeTo est la fin de l'agrégation : disponible seulement après cette heure.
        date=(period.get('datetimeTo') or row.get('datetime',{})).get('utc')
        if not date:
            continue
        timestamp=pd.Timestamp(date)
        if timestamp.tzinfo is None:
            raise ErreurCollecte('Horodatage source sans fuseau')
        timestamp=timestamp.tz_convert('UTC')
        value=row.get('value')
        if value is None or not math.isfinite(float(value)) or float(value)<0:
            continue
        if not debut<=timestamp<=fin:
            continue
        records.append({'timestamp':timestamp,'sensor_id':str(sensor_id),'pm25':float(value),
                        'unit':'µg/m³','source':'OpenAQ','nature':'mesure','aggregation':'moyenne horaire terminant à timestamp'})
    d=pd.DataFrame(records,columns=['timestamp','sensor_id','pm25','unit','source','nature','aggregation'])
    if len(d):
        d=d.sort_values('timestamp').drop_duplicates(['sensor_id','timestamp'],keep='last')
    return d


def meteo(latitude,longitude,debut=None,fin=None,session=None):
    variables='temperature_2m,relative_humidity_2m,dew_point_2m,surface_pressure,precipitation,wind_speed_10m,wind_direction_10m'
    params={'latitude':latitude,'longitude':longitude,'hourly':variables,'timezone':'UTC','wind_speed_unit':'kmh'}
    if debut and fin:
        url='https://archive-api.open-meteo.com/v1/archive'
        params.update(start_date=str(debut)[:10],end_date=str(fin)[:10])
        nature='réanalyse météorologique; pas une observation de station'
    else:
        url='https://api.open-meteo.com/v1/forecast'
        params.update(past_days=3,forecast_days=1)
        nature='sortie de modèle météorologique; pas une observation de station'
    body=obtenir(url,params,session=session)
    h=body.get('hourly')
    if not h or not h.get('time'):
        raise ErreurCollecte('Aucune heure météo reçue')
    d=pd.DataFrame(h).rename(columns={'time':'timestamp','temperature_2m':'temperature','relative_humidity_2m':'humidity',
        'dew_point_2m':'dewpoint','surface_pressure':'pressure','precipitation':'rain','wind_speed_10m':'wind_speed','wind_direction_10m':'wind_direction_deg'})
    d['timestamp']=pd.to_datetime(d.timestamp,utc=True)
    # En mode actuel, les heures futures ne sont jamais présentées comme observations actuelles.
    if not debut:
        d=d.loc[d.timestamp.le(pd.Timestamp.now(tz='UTC'))].copy()
    d['source']='Open-Meteo'
    d['nature']=nature
    return d


def sauvegarder_mesures(d,chemin='runtime/collecte.sqlite3'):
    Path(chemin).parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(chemin) as db:
        db.execute('CREATE TABLE IF NOT EXISTS observations (source TEXT,sensor_id TEXT,timestamp TEXT,contenu TEXT,PRIMARY KEY(source,sensor_id,timestamp))')
        for row in d.to_dict('records'):
            db.execute('INSERT INTO observations VALUES(?,?,?,?) ON CONFLICT(source,sensor_id,timestamp) DO UPDATE SET contenu=excluded.contenu',
                (row['source'],str(row['sensor_id']),str(row['timestamp']),json.dumps(row,default=str,ensure_ascii=False)))


def etat_couverture(d,maintenant=None):
    maintenant=pd.Timestamp(maintenant) if maintenant is not None else pd.Timestamp.now(tz='UTC')
    if d.empty:
        return {'statut':'aucune mesure','stations':0,'prevision_autorisee':False}
    dernier=pd.to_datetime(d.timestamp,utc=True).max()
    age=(maintenant-dernier).total_seconds()/3600
    return {'statut':'récent' if 0<=age<=3 else 'retard ou horloge incohérente',
        'derniere_mesure_utc':dernier.isoformat(),'age_heures':round(age,2),'stations':int(d.sensor_id.nunique()),
        'prevision_autorisee':False,
        'raison':'Correspondance des 12 stations, historique complet, météo disponible à l’émission et validation récente du modèle requis avant activation.'}
