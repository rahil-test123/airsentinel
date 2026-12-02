"""Vue intégrée de collecte : aucune prévision historique présentée comme actuelle."""
from pathlib import Path
import pandas as pd
import streamlit as st
from .collecte import OpenAQ,meteo,ErreurCollecte,sauvegarder_mesures,etat_couverture


def afficher():
    st.title('AirSentinel')
    st.caption('Données actuelles · origine et date de disponibilité vérifiables')
    st.info('La collecte actuelle est séparée du rejeu UCI. Les modèles historiques ne sont pas activés pour ces nouvelles stations.')
    st.subheader('Collecter une mesure')
    sensor=st.number_input('Identifiant du capteur PM2.5 OpenAQ',min_value=1,value=1,step=1)
    st.caption('Choisir un identifiant dans le catalogue des stations, puis dans sa liste de capteurs PM2.5. La clé se configure dans .env.')
    a,b=st.columns(2)
    if a.button('Rechercher les stations à Pékin'):
        try:
            body=OpenAQ().stations()
            rows=[]
            for item in body.get('results',[]):
                for s in item.get('sensors',[]):
                    if s.get('parameter',{}).get('name')=='pm25':
                        rows.append({'station':item.get('name'),'location_id':item.get('id'),'sensor_id':s.get('id'),
                            'debut':item.get('datetimeFirst',{}).get('utc'),'fin':item.get('datetimeLast',{}).get('utc'),
                            'instrument':item.get('instruments'),'reference':item.get('isMonitor')})
            st.session_state['catalogue_openaq']=rows
        except ErreurCollecte as e:st.warning(str(e))
    if 'catalogue_openaq' in st.session_state:
        st.dataframe(st.session_state['catalogue_openaq'],hide_index=True)
    if b.button('Récupérer les dernières 72 heures'):
        try:
            end=pd.Timestamp.now(tz='UTC').floor('h')
            d=OpenAQ().heures(sensor,end-pd.Timedelta(hours=72),end)
            sauvegarder_mesures(d)
            st.session_state['mesures_actuelles']=d
        except ErreurCollecte as e:st.warning(str(e))
    d=st.session_state.get('mesures_actuelles')
    if d is not None:
        status=etat_couverture(d)
        st.caption(f"État : {status['statut']} · dernière mesure : {status.get('derniere_mesure_utc','aucune')}")
        if len(d):
            st.line_chart(d.set_index('timestamp').pm25,y_label='PM2.5 (µg/m³)')
            st.dataframe(d,hide_index=True)
            st.download_button('Exporter les mesures UTC',d.to_csv(index=False),'mesures_openaq_utc.csv')
    st.subheader('Météo de Pékin')
    st.caption('Open-Meteo fournit des sorties de modèles météorologiques, pas des mesures instrumentales de vos capteurs.')
    if st.button('Actualiser la météo'):
        try:
            st.session_state['meteo_actuelle']=meteo(39.98,116.4)
        except ErreurCollecte as e:st.warning(str(e))
    weather=st.session_state.get('meteo_actuelle')
    if weather is not None:st.dataframe(weather.tail(24),hide_index=True)
    st.markdown('[Sources OpenAQ](https://docs.openaq.org/) · [Source météo Open-Meteo](https://open-meteo.com/en/docs)')
