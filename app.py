"""
Projet 31 — Interface de démonstration (Streamlit)

    streamlit run app.py

Choisir une date, lancer un ou plusieurs cycles, et voir ce que chaque agent a décidé.
"""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents.regles import niveau_de, resume_previsions
from main import injecter_derive
from superviseur import Superviseur
from projet31.systeme import SystemeComplet
from projet31.contrats import forecast_fiche
from forecasting.features import latest
from forecasting.models import predict

st.set_page_config(page_title="AirSentinel · Qualité de l’air", layout="wide")


@st.cache_data(ttl=300, show_spinner=False)
def fond_de_carte_disponible():
    """Le fond de carte se télécharge sur Internet : sans connexion, on bascule sur un plan simple."""
    try:
        import requests
        requests.head("https://basemaps.cartocdn.com/light_all/0/0/0.png", timeout=2)
        return True
    except Exception:
        return False


def figure_carte(couches, hauteur, zoom, stations_etiquettes=None):
    """`couches` : liste de dict(lat, lon, nom, couleur, taille, texte). En ligne : carte réelle ;
    hors ligne : même points sur un plan latitude/longitude, avec le nom des stations."""
    en_ligne = st.session_state.get("mode_carte", "Automatique") == "Automatique" and fond_de_carte_disponible()
    fig = go.Figure()
    for c in couches:
        if en_ligne:
            fig.add_trace(go.Scattermap(lat=c["lat"], lon=c["lon"], mode="markers", name=c["nom"],
                marker=dict(size=c["taille"], color=c["couleur"]), text=c["texte"], hoverinfo="text"))
        else:
            fig.add_trace(go.Scatter(x=c["lon"], y=c["lat"], mode="markers", name=c["nom"],
                marker=dict(size=c["taille"], color=c["couleur"], line=dict(width=1, color="white")),
                text=c["texte"], hoverinfo="text"))
    if en_ligne:
        fig.update_layout(map=dict(style="carto-positron", center=dict(lat=40.05, lon=116.4), zoom=zoom))
    else:
        if stations_etiquettes is not None:
            fig.add_trace(go.Scatter(x=stations_etiquettes.lon, y=stations_etiquettes.lat + 0.018, mode="text",
                text=stations_etiquettes.station, textfont=dict(size=10, color="#5E6476"), showlegend=False, hoverinfo="skip"))
        fig.update_xaxes(title="longitude", showgrid=True, gridcolor="#ECEEF3", zeroline=False)
        fig.update_yaxes(title="latitude", showgrid=True, gridcolor="#ECEEF3", zeroline=False, scaleanchor="x", scaleratio=1.3)
        fig.update_layout(plot_bgcolor="white", annotations=[dict(text="Plan hors ligne (fond de carte indisponible)",
            xref="paper", yref="paper", x=0, y=1.06, showarrow=False, font=dict(size=11, color="#5E6476"))])
    fig.update_layout(height=hauteur, margin=dict(l=0, r=0, t=24, b=0), legend=dict(bgcolor="rgba(255,255,255,.85)"))
    return fig


COUL_NIVEAU = {"faible": "#2E9E6B", "modéré": "#D9A21B", "élevé": "#E2603A", "très élevé": "#B4235A"}
COUL_STATUT = {"fiable": "#0F9A85", "recalibré": "#5457D6", "exclu": "#D63A3A", "sans mesure": "#9AA0B1"}
COUL_AGENT = {"Collecteur": "#E2603A", "Calibrateur": "#E2603A", "Superviseur": "#5457D6", "Critique": "#5457D6",
              "Prévisionniste": "#0F9A85", "Recommandeur": "#0F9A85"}

st.markdown("""<style>
.block-container{padding:1.8rem 2.2rem 3rem;max-width:1480px}
h1{font-size:2rem!important;letter-spacing:-.035em;font-weight:650!important;color:#192737;padding-bottom:.15rem!important}
h2{font-size:1.15rem!important;font-weight:600!important;letter-spacing:-.015em;color:#233247}
h3{font-size:1rem!important;font-weight:600!important;color:#233247}
.carte{border-radius:6px;padding:14px 18px;border:1px solid #E3E6EE;background:#fff}
.niveau{display:inline-block;padding:4px 12px;border-radius:99px;color:#fff;font-weight:700}
.ligne{padding:6px 10px;border-left:4px solid;margin:4px 0;background:#F7F8FB;border-radius:6px;font-size:.92rem}
.petit{color:#5E6476;font-size:.85rem}
.eyebrow{font-size:.72rem;letter-spacing:.14em;font-weight:600;color:#617085;margin:0 0 .5rem}
.sidebar-brand{font-size:1.05rem;font-weight:650;color:#233247;margin:.2rem 0}
.context-row{display:flex;justify-content:space-between;gap:14px;padding:11px 0;border-bottom:1px solid #EDF0F4;font-size:.88rem;color:#677487}
.context-row strong{color:#263448;font-weight:550;text-align:right}
[data-testid="stMetric"]{padding:12px 16px;border:1px solid #E5E9F0;border-radius:6px;background:#fff}
[data-testid="stMetricValue"]{font-size:1.55rem;font-weight:550;color:#243448}
[data-testid="stMetricLabel"]{color:#667386}
[data-testid="stSidebar"]{background:#F5F7FA;border-right:1px solid #E5E9F0}
[data-testid="stSidebar"] .block-container{padding-top:1.2rem}
[data-testid="stSidebar"] h2{font-size:.95rem!important}
[data-baseweb="tab-list"]{gap:20px;border-bottom:1px solid #E5E9F0}
[data-baseweb="tab"]{font-size:.86rem;padding-right:0;padding-left:0}
[data-testid="stButton"] button{border-radius:5px;font-weight:500}
@media(max-width:700px){.block-container{padding:1.2rem 1rem 2rem}h1{font-size:1.7rem!important}.context-row{flex-wrap:wrap}}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def superviseur(derive: bool, source='reference', profil='interface', critique_llm=False):
    s = SystemeComplet(memoire='runtime/memoire.sqlite3',espace=profil,source=source,critique_llm=critique_llm)
    if derive:
        injecter_derive(s)
    return s


@st.cache_data(show_spinner=False)
def controle_modeles():
    """Vérifie avant tout calcul que les modèles sont intacts et lisibles avec la version installée."""
    from forecasting.stockage import ModeleAltere, verifier, verifier_xgboost
    try:
        verifier_xgboost()
        for f in ['calibrateur.joblib','calibrateur_complet.joblib','previsionniste.joblib','xgboost.joblib','prophet.joblib']:
            verifier(Path('models')/f)
    except ModeleAltere as err:
        return str(err)
    return None


probleme_modeles=controle_modeles()
if probleme_modeles:
    st.error('Les modèles ne peuvent pas être chargés.')
    st.markdown(probleme_modeles)
    st.stop()


# ------------------------------------------------------------------ barre latérale
st.sidebar.markdown('<div class="sidebar-brand">AirSentinel</div>',unsafe_allow_html=True)
st.sidebar.caption("Qualité de l’air · Pékin")
mode_donnees=st.sidebar.selectbox('Mode des données',['Rejeu historique','Collecte actuelle'])
if mode_donnees=='Collecte actuelle':
    from projet31.interface_actuelle import afficher
    afficher()
    st.stop()
st.sidebar.divider()
st.sidebar.subheader("Configuration de l’analyse")
SCENARIOS = {
    "Libre": None,
    "Journée normale (10/04/2016)": ("2016-04-10", 12, False, False),
    "Pic de pollution (20/12/2016)": ("2016-12-20", 12, False, False),
    "Risque très élevé (28/01/2017)": ("2017-01-28", 2, False, False),
    "Panne d'un capteur (02/06/2016)": ("2016-06-02", 12, False, False),
    "Capteur bloqué (10/11/2015)": ("2015-11-10", 18, False, False),
    "Capteur hors ligne (06/09/2016)": ("2016-09-06", 12, False, False),
    "Erreur du Recommandeur (10/04/2016)": ("2016-04-10", 12, True, False),
    "Vieillissement d'un capteur (28/09/2016)": ("2016-09-28", 12, False, True),
}
scenario_url=st.query_params.get('scenario','Libre')
choix = st.sidebar.selectbox("Scénario", list(SCENARIOS),index=list(SCENARIOS).index(scenario_url) if scenario_url in SCENARIOS else 0)
sc = SCENARIOS[choix]
date = st.sidebar.date_input("Date", pd.Timestamp(sc[0] if sc else "2016-04-10"),
                             min_value=pd.Timestamp("2013-03-04"), max_value=pd.Timestamp("2017-02-26"))
heure = st.sidebar.slider("Heure (Pékin)", 0, 23, sc[1] if sc else 12)
with st.sidebar.expander("Tests de robustesse",expanded=bool(sc and (sc[2] or sc[3]))):
    erreur = st.checkbox("Injecter une erreur de conseil", sc[2] if sc else False,
                         help="Premier essai volontairement incorrect pour vérifier le rejet et la réécriture")
    derive = st.checkbox("Dérive de LC_Wanliu (+30 %)", sc[3] if sc else False)
    nb = st.slider("Cycles successifs, espacés de 6 h", 1, 16, 1,
                   help="Observe la mémoire des agents : exclusion, réintégration et recalibration")
    source=st.selectbox('Entrée du Prévisionniste',['reference','calibre'],format_func=lambda s:'Stations officielles' if s=='reference' else 'Capteurs calibrés · transfert expérimental')
    critique_llm=st.checkbox('Relecture supplémentaire par le LLM local',False)
    profil=st.text_input('Profil de mémoire SQLite','interface')

    st.caption('Utiliser un profil différent pour chaque démonstration indépendante.')
manuel = st.sidebar.checkbox("Validation humaine manuelle", True,
                             help="Si le risque est très élevé, le conseil attend votre accord avant publication")
lancer = st.sidebar.button("Exécuter le cycle", type="primary" if "etat" in st.session_state else "secondary", width="stretch")
lancer = lancer or st.session_state.pop("demarrer_accueil", False)
horizon_vue = st.sidebar.radio("Horizon exploré", [24, 48], format_func=lambda h: f"+{h} h", horizontal=True)
stations_connues = pd.read_csv("data/stations.csv").station.tolist()
stations_vue = st.sidebar.multiselect("Stations affichées", stations_connues, stations_connues)
st.sidebar.radio('Fond de carte',['Automatique','Plan hors ligne'],key='mode_carte',horizontal=True,
                 help='Automatique : carte réelle si Internet est disponible, plan simple sinon')
st.sidebar.caption("Horaires de Pékin · UTC+8")
with st.sidebar.expander("À propos des données"):
    st.caption("Observations historiques de mars 2013 à février 2017. Douze stations officielles; cinq capteurs bas coût simulés dans la version complète. Nettoyage causal. Le conseil concerne +24 h.")

st.markdown('<div class="eyebrow">OBSERVATOIRE ENVIRONNEMENTAL / PÉKIN</div>',unsafe_allow_html=True)
st.title("AirSentinel")
st.caption("Surveillance et prévision de la qualité de l’air · rejeu historique à Pékin · 2013–2017")

if lancer:
    s = superviseur(derive,source,profil,critique_llm)
    s.demander_validation = (lambda c: None) if manuel else None
    debut = pd.Timestamp(date) + pd.Timedelta(hours=heure)
    journal = []
    with st.status("Les agents analysent les observations…", expanded=False) as avancement:
        for k in range(nb):
            e = s.cycle(debut + pd.Timedelta(hours=6 * k), injecter_erreur_conseil=erreur)
            journal += e["journal"]
        avancement.update(label=f"Analyse terminée · {nb} cycle(s) · {e['statut']}", state="complete", expanded=False)
    st.session_state.update(etat=e, journal=journal, decision_humaine=None)

if "etat" in st.session_state and st.sidebar.button("Retour à l’accueil", width="stretch"):
    for key in ["etat", "journal", "decision_humaine"]:
        st.session_state.pop(key, None)
    st.rerun()

with st.sidebar.expander('Reprendre une analyse enregistrée'):
    if st.button('Charger la dernière analyse du profil'):
        saved=superviseur(derive,source,profil,critique_llm).memoire.dernier_cycle()
        if saved is None:
            st.info('Aucune analyse enregistrée pour ce profil.')
        else:
            st.session_state.update(etat=saved,journal=saved['journal'],decision_humaine=None)
            st.rerun()

if "etat" not in st.session_state:
    a,b,c = st.columns(3)
    a.metric("Stations officielles", len(stations_connues))
    b.metric("Capteurs simulés", 5 if Path('data/complet/cinquieme_capteur.csv').exists() else 4)
    c.metric("Période observée", "2013–2017")
    st.write("")
    gauche,droite = st.columns([1.7,1], gap="large")
    with gauche:
        st.subheader("Réseau de surveillance")
        stations=pd.read_csv("data/stations.csv")
        stations=stations[stations.station.isin(stations_vue)]
        carte=figure_carte([dict(lat=stations.lat,lon=stations.lon,nom="Stations officielles",couleur="#5457D6",
            taille=14,texte=stations.station)],380,8,stations)
        carte.update_layout(showlegend=False)
        st.plotly_chart(carte,width="stretch",key="carte_accueil")
        st.caption(f"{len(stations)} station(s) affichée(s) · position des stations officielles · données UCI")
    with droite:
        st.subheader("Analyse sélectionnée")
        with st.container(border=True):
            st.markdown(f'''<div class="context-row"><span>Date du cycle</span><strong>{pd.Timestamp(date).strftime('%d/%m/%Y')}</strong></div>
            <div class="context-row"><span>Heure locale</span><strong>{heure:02d}:00 · UTC+8</strong></div>
            <div class="context-row"><span>Stations</span><strong>{len(stations_vue)} sur 12</strong></div>
            <div class="context-row"><span>Prévisions produites</span><strong>+24 h et +48 h</strong></div>
            <div class="context-row"><span>Validation humaine</span><strong>{"Manuelle" if manuel else "Automatique · démo"}</strong></div>''',unsafe_allow_html=True)
            st.write("")
            if st.button("Lancer l’analyse",type="primary",width="stretch",key="lancer_accueil"):
                st.session_state["demarrer_accueil"]=True
                st.rerun()
            st.caption("Le cycle contrôle les capteurs, calcule les prévisions et soumet le conseil à la vérification.")
        st.caption("Rejeu historique. Une pollution très élevée requiert votre accord lorsque la validation manuelle est active.")
    st.subheader("Validation des prévisions")
    st.caption("Évaluation sur mars 2016–février 2017. MAE exprimée en µg/m³.")
    resultats=json.loads(Path("resultats/E2_prevision.json").read_text(encoding="utf-8"))
    colonnes=st.columns(2)
    for col,h in zip(colonnes,[24,48]):
        modele=resultats["selection"][str(h)]
        score=resultats["modeles"][modele][str(h)]["test"]
        couverture=resultats["intervalles"][str(h)]["couverture_test"]
        col.metric(f"MAE à +{h} h · {modele}",f"{score['MAE']:.2f}".replace('.',','))
        col.caption(f"{score['n']:,} observations test · couverture mesurée de l’intervalle à 90 % : {couverture:.1%}")
    st.caption("Les résultats détaillés, les explications et le journal des décisions sont disponibles après l’exécution d’un cycle.")
    st.stop()

e, journal = st.session_state["etat"], st.session_state["journal"]
st.caption(f"Heure du cycle : {pd.Timestamp(e['heure']).strftime('%Y-%m-%d %H:%M')} · Pékin (UTC+8) · source {e.get('source_prevision','reference')}")
if pd.Timestamp(e["heure"]) < pd.Timestamp("2016-03-01"):
    st.warning("Ce scénario est dans la période d’apprentissage : démonstration de fonctionnement, sans valeur d’évaluation hors échantillon.")
r = resume_previsions(e["previsions"])
cap = e["capteurs"]

# ------------------------------------------------------------------ indicateurs
c1, c2, c3, c4, c5 = st.columns(5)
c1.markdown(f"**Niveau prévu à +24 h**<br><span class='niveau' style='background:{COUL_NIVEAU[r['niveau']]}'>{r['niveau']}</span>",
            unsafe_allow_html=True)
c2.metric("PM2.5 médian prévu", f"{r['pm25_ville']:.0f} µg/m³")
c3.metric("Station la plus touchée", r["station_max"], f"{r['pm25_max']:.0f} µg/m³", delta_color="off")
c4.metric("Capteurs bas coût retenus", f"{(cap.statut.isin(['fiable', 'recalibré'])).sum()} / {len(cap)}")
c5.metric("Statut du conseil", e["statut"])

# ------------------------------------------------------------------ conseil
cp = e.get("conseil_publie")
st.caption(f"Moteur du conseil : {e['conseil']['auteur']} · version {e['conseil']['version']} · horizon +24 h")
if e.get("validation", {}).get("statut") == "validé automatiquement":
    st.info("Validation accordée automatiquement par le Superviseur initial : mode démonstration, sans approbation humaine réelle.")
if e["statut"] == "conseil en attente":
    st.warning("**Risque très élevé : validation humaine requise avant publication.**")
    st.write("Brouillon validé par le Critique, en attente de l’opérateur :")
    st.write(e["conseil"]["texte_public"])
    st.write(e["conseil"]["texte_sensibles"])
    a, b, _ = st.columns([1, 1, 4])
    if a.button("Valider et publier"):
        if e.get('cycle_id'):
            e=superviseur(derive,source,profil,critique_llm).valider_cycle(e['cycle_id'],True)
            st.session_state.update(etat=e,journal=e['journal'],decision_humaine='validé')
            st.rerun()
        e["validation"] = {"statut": "validé", "requise": True}
        e["conseil_publie"], e["statut"] = e["conseil"], "publié"
        journal.append({"heure": str(e["heure"]), "agent": "Opérateur", "decision": "validation humaine", "raison": "Conseil approuvé explicitement dans le dashboard"})
        st.session_state["decision_humaine"] = "validé"; st.rerun()
    if b.button("Refuser"):
        if e.get('cycle_id'):
            e=superviseur(derive,source,profil,critique_llm).valider_cycle(e['cycle_id'],False)
            st.session_state.update(etat=e,journal=e['journal'],decision_humaine='refusé')
            st.rerun()
        e["validation"] = {"statut": "refusé", "requise": True}
        e["conseil_publie"], e["statut"] = None, "conseil refusé"
        journal.append({"heure": str(e["heure"]), "agent": "Opérateur", "decision": "refus humain", "raison": "Conseil refusé explicitement dans le dashboard"})
        st.session_state["decision_humaine"] = "refusé"; st.rerun()
elif e["statut"] == "conseil refusé":
    st.error("Conseil refusé par l'opérateur : rien n'est publié.")
elif e["statut"] == "publié" and cp is not None and e.get("critique", {}).get("valide"):
    with st.container(border=True):
        st.markdown(f"**Conseil publié · {cp['niveau']} · version {cp['version']}**")
        st.write(cp["texte_public"])
        st.write(cp["texte_sensibles"])
elif e["statut"] == "repli" and cp:
    st.warning("Message prudent de repli fondé sur les mesures actuelles; ce n’est pas un conseil de prévision validé.")
    st.write(cp["texte_public"])
else:
    st.warning("Aucun conseil de prévision validé n’est publié.")

st.write("")
t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Carte", "Prévisions", "Décisions", "Parcours des agents", "Calibration et contrôle", "Évaluation", "Explicabilité"])

# ------------------------------------------------------------------ carte
with t1:
    p24 = e["previsions"][(e["previsions"].horizon_h == horizon_vue) & e["previsions"].station.isin(stations_vue)].copy()
    p24["niveau"] = p24.pm25_pred.apply(niveau_de)
    couches = []
    for niv, g in p24.groupby("niveau"):
        couches.append(dict(lat=g.lat, lon=g.lon, nom=f"Station officielle réelle · {niv}", couleur=COUL_NIVEAU[niv], taille=18,
                            texte=[f"{s} : {v:.0f} µg/m³ prévus" for s, v in zip(g.station, g.pm25_pred)]))
    for stt, g in cap.groupby("statut"):
        couches.append(dict(lat=g.lat, lon=g.lon, nom=f"Capteur simulé · {stt}", couleur=COUL_STATUT.get(stt, "#666"), taille=11,
                            texte=[f"{c} ({stt}) : brut {a} → corrigé {b} µg/m³, fiabilité {f}"
                                   for c, a, b, f in zip(g.sensor_id, g.pm25_raw, g.pm25_cal, g.reliability)]))
    fig = figure_carte(couches, 520, 8.3, p24[["station", "lat", "lon"]])
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Prévision à +{horizon_vue} h · source : {e.get('source_prevision','reference')}. Les capteurs bas coût sont simulés. Le mode calibré constitue un transfert expérimental vers les stations voisines.")
    st.dataframe(cap.rename(columns={"sensor_id": "capteur", "station_ref": "station voisine", "pm25_raw": "brut",
                                     "pm25_cal": "corrigé", "reliability": "fiabilité"}).drop(columns=["lat", "lon"]),
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ prévisions
with t2:
    p = p24.sort_values("pm25_pred")
    fig = go.Figure(go.Bar(x=p.pm25_pred, y=p.station, orientation="h",
                           marker_color=[COUL_NIVEAU[n] for n in p.niveau],
                           error_x=dict(type="data", symmetric=False, array=p.pm25_high - p.pm25_pred,
                                        arrayminus=p.pm25_pred - p.pm25_low, color="#5E6476")))
    for x, lab in [(75, "pic (75)"), (150, "très élevé (150)")]:
        fig.add_vline(x=x, line_dash="dash", line_color="#5E6476", annotation_text=lab)
    fig.update_layout(height=430, xaxis_title=f"PM2.5 prévu à +{horizon_vue} h (µg/m³), intervalle nominal 90 %", margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")
    ref = e["fenetre_ref"]
    if stations_vue:
        station_histoire = st.selectbox("Historique et prévisions de la station", stations_vue,
                                        index=stations_vue.index("Dongsi") if "Dongsi" in stations_vue else 0)
        hist = ref[ref.station.eq(station_histoire)].sort_values("timestamp")
        fig2 = go.Figure(go.Scatter(x=hist.timestamp, y=hist.pm25, name="historique disponible", line=dict(color="#5457D6")))
        future = e["previsions"][e["previsions"].station.eq(station_histoire)].sort_values("horizon_h")
        fig2.add_trace(go.Scatter(x=future.cible, y=future.pm25_pred, mode="markers", name="prévisions +24 / +48 h",
            marker=dict(size=12,color="#0F9A85",symbol="diamond"),
            error_y=dict(type="data",symmetric=False,array=future.pm25_high-future.pm25_pred,arrayminus=future.pm25_pred-future.pm25_low)))
        fig2.update_layout(height=340,yaxis_title="PM2.5 (µg/m³)",xaxis_title="Heure locale de Pékin (UTC+8)",margin=dict(t=20))
        st.plotly_chart(fig2,width="stretch")
    st.caption("Les deux points futurs sont des prévisions horaires, sans interpolation de trajectoire ni moyenne journalière.")
    st.caption(f"Agent utilisé : {superviseur(derive).previsionniste.nom}")
    st.dataframe(e["previsions"][e["previsions"].station.isin(stations_vue)],hide_index=True,width="stretch")
    st.download_button("Télécharger forecast.csv",e["previsions"].to_csv(index=False),"forecast.csv","text/csv")
    st.download_button('Exporter au format de la fiche · UTC',forecast_fiche(e['previsions']).to_csv(index=False),'forecast_utc.csv','text/csv')
    with st.expander("Comparer les trois modèles sur ce cycle"):
        import joblib
        @st.cache_resource
        def candidats_rahil():
            from forecasting.stockage import charger
            return charger("models/xgboost.joblib"),charger("models/prophet.joblib")
        bundle=superviseur(derive).previsionniste.modele
        meta,x=latest(ref,e["heure"],bundle["stations"],bundle["features"])
        xgb,prophet=candidats_rahil()
        compare=meta[["station"]].reset_index(drop=True)
        for name,models in [("Persistence",{}),("XGBoost",xgb),("Prophet",prophet)]:
            compare[name]=predict(name,models,horizon_vue,meta,x)
        st.dataframe(compare[compare.station.isin(stations_vue)],hide_index=True,width="stretch")

# ------------------------------------------------------------------ journal
with t3:
    st.caption("Chaque ligne est une décision prise par un agent pendant le ou les cycles lancés.")
    versions=[j for j in journal if j["agent"]=="Recommandeur" and "conseil" in j]
    if versions:
        with st.expander("Versions du conseil, rejets et réécritures",expanded=True):
            for j in versions:
                c=j["conseil"]
                st.markdown(f"**Version {c['version']} · {c['auteur']}**")
                st.write(c["texte_public"])
                st.write(c["texte_sensibles"])
                st.caption(j["raison"])
            st.caption("Ces versions sont des traces de rédaction. Seul le panneau « Conseil publié » désigne une version effectivement validée et diffusée.")
    agents = sorted({j["agent"] for j in journal})
    filtre = st.multiselect("Agents", agents, agents)
    for j in journal:
        if j["agent"] not in filtre:
            continue
        cap_txt = f" · <b>{j['capteur']}</b>" if "capteur" in j else ""
        st.markdown(f"<div class='ligne' style='border-color:{COUL_AGENT.get(j['agent'], '#999')}'>"
                    f"<span class='petit'>{j['heure'][:16]}</span> · <b>{j['agent']}</b> · <i>{j['decision']}</i>{cap_txt}<br>{j['raison']}</div>",
                    unsafe_allow_html=True)

# ------------------------------------------------------------------ graphe
with t4:
    dernier = [j for j in journal if j["heure"] == str(e["heure"])]
    vus = {j["agent"] for j in dernier}
    rejets = sum(1 for j in dernier if j["decision"].startswith("rejet"))
    val = any(j["decision"] == "validation humaine" for j in dernier)
    actif = lambda n: 'style=filled, fillcolor="#ECECFC", color="#5457D6", penwidth=2' if n else 'color="#C9CDD8", fontcolor="#9AA0B1"'
    dot = f"""digraph G {{ rankdir=LR; node [shape=box, style=rounded, fontname="Helvetica", fontsize=20, margin="0.25,0.15"]; edge [fontname="Helvetica", fontsize=15];
    collecteur [label="Collecteur", {actif('Collecteur' in vus)}];
    calibrateur [label="Calibrateur", {actif('Calibrateur' in vus)}];
    controle [label="Superviseur\\ncontrôle des données", {actif(True)}];
    prev [label="Prévisionniste", {actif('Prévisionniste' in vus)}];
    reco [label="Recommandeur", {actif('Recommandeur' in vus)}];
    critique [label="Critique", {actif('Critique' in vus)}];
    humain [label="Validation humaine", {actif(val)}];
    publier [label="Publication", {actif(True)}];
    collecteur -> calibrateur -> controle -> prev -> reco -> critique;
    critique -> reco [label="rejeté ({rejets})", color="#E2603A", fontcolor="#E2603A"];
    critique -> prev [label="prévision rejetée", style=dashed, color="#C9CDD8", fontcolor="#9AA0B1"];
    critique -> humain [label="risque très élevé"]; humain -> publier; critique -> publier [label="validé"]; }}"""
    st.graphviz_chart(dot, width="stretch")
    st.caption("En couleur : les étapes parcourues lors du dernier cycle. La flèche orange compte les renvois du Critique.")

# ------------------------------------------------------------------ résultats
with t5:
    if Path('resultats/E1_complet.json').exists():
        complet=json.loads(Path('resultats/E1_complet.json').read_text(encoding='utf-8'))
        st.subheader('E1 · Correction des cinq capteurs simulés (test mars 2016 – février 2017, hors pannes)')
        noms_e1={'aucune':'Sans correction','lineaire_simple':'Régression simple','lineaire_humidite':'Régression + humidité',
                 'polynomiale_humidite':'Régression polynomiale (humidité, température)','xgboost':'XGBoost','epa_barkjohn_2021_transfert':'Formule EPA (transfert)'}
        st.dataframe(pd.DataFrame(complet['test_hors_pannes']).T.rename(index=noms_e1).rename_axis('méthode'),width='stretch')
        st.caption(f"Méthode choisie automatiquement sur la validation : {noms_e1.get(complet['selection'],complet['selection'])}. "
                   "Les capteurs suivent un modèle d’erreur physique différent de la forme apprise (simulation v3).")
        if 'transfert_capteur_jamais_vu' in complet:
            st.markdown('**Capteur jamais vu** : modèle appris sur les quatre autres capteurs, sans co-localisation du capteur testé.')
            t=complet['transfert_capteur_jamais_vu']
            st.dataframe(pd.DataFrame({noms_e1.get(m,m):{k:v['MAE'] for k,v in d.items() if k!='moyenne_MAE'} for m,d in t.items()}).round(2),width='stretch')
    if os.path.exists("resultats/E1_calibration.json"):
        e1 = json.load(open("resultats/E1_calibration.json"))
        if 'detection_pannes' in e1:
            d=e1['detection_pannes']
            st.subheader('Détection des pannes simulées')
            c1,c2,c3=st.columns(3)
            c1.metric('Encrassement LC_Guanyuan',f"{d['derive_LC_Guanyuan']['part_heures_detectees']:.0%} des heures",f"détecté en {d['derive_LC_Guanyuan']['delai_detection_h']} h",delta_color='off')
            c2.metric('Valeur bloquée LC_Changping',f"{d['bloque_LC_Changping']['part_heures_detectees']:.0%} des heures",f"détecté en {d['bloque_LC_Changping']['delai_detection_h']} h",delta_color='off')
            c3.metric('Fausses alertes hors panne',f"{d['fausses_alertes_hors_panne']:.2%}")
            if 'erreur_max_apprise' in e1:
                st.caption(f"Seuil de fiabilité appris sur la validation (erreur relative tolérée : {e1['erreur_max_apprise']}). "
                           "La bande normale du biais propre est aussi apprise sur la validation.")
    if Path('resultats/E5_complet.json').exists():
        v3=json.loads(Path('resultats/E5_complet.json').read_text(encoding='utf-8'))
        st.subheader('E5 · Effet des boucles agentiques sur une année (cinq capteurs)')
        st.dataframe(pd.DataFrame(v3['resultats']).T,width='stretch')
        st.caption(v3['protocole']+' · '+v3['validation_humaine']+' · '+v3['llm'])
    with st.expander("Historique des versions précédentes"):
        st.caption("Résultats conservés pour la traçabilité ; ils ne correspondent plus aux modèles actuels.")
        historical=Path("resultats/historique/E5_boucles_avant_correction.json")
        if historical.exists():
            st.markdown("E5 initial (agents provisoires)")
            st.dataframe(pd.DataFrame(json.loads(historical.read_text(encoding="utf-8"))),width="stretch")
        if Path("resultats/comparaison_correction_causale.json").exists():
            comparison=json.loads(Path("resultats/comparaison_correction_causale.json").read_text(encoding="utf-8"))
            st.markdown("Impact de la correction du nettoyage (modèles v2, mêmes cibles mesurées)")
            compared=[]
            for h,v in comparison["horizons"].items():
                m=v["mesures_communes_modele_retenu"]
                compared.append({"horizon":h,"n":m["causal"]["n"],"MAE avant":m["avant"]["MAE"],"MAE causale":m["causal"]["MAE"],"delta MAE":m["delta_MAE"]})
            st.dataframe(pd.DataFrame(compared),hide_index=True,width="stretch")

with t6:
    e2=json.loads(Path("resultats/E2_prevision.json").read_text(encoding="utf-8"))
    st.subheader("E2 · Prévision horaire : quatre modèles, mêmes observations test")
    m=e2["modeles"]
    st.info(f"**Résultat vérifiable (informations disponibles à t)** : XGBoost sans météo prévue, MAE {m['XGBoost']['24']['test']['MAE']:.2f} µg/m³ à +24 h "
            f"et {m['XGBoost']['48']['test']['MAE']:.2f} à +48 h.  \n**Expérience simulée** : avec une météo prévue construite à partir des observations futures bruitées "
            f"(aucune archive de prévisions n’existe pour 2013–2017), MAE {m['XGBoost_meteo']['24']['test']['MAE']:.2f} et {m['XGBoost_meteo']['48']['test']['MAE']:.2f}. "
            "Ce second score indique le gain possible avec une vraie prévision météo ; il reste à confirmer.")
    noms_e2={'Persistence':'Persistance','XGBoost':'XGBoost','Prophet':'Prophet','XGBoost_meteo':'XGBoost + météo simulée'}
    scores=[]
    for name,hs in e2["modeles"].items():
        for h,vals in hs.items():
            scores.append({"modèle":noms_e2.get(name,name),"horizon":int(h),"retenu":e2["selection"][h]==name,
                "MAE 5 saisons (sélection)":vals["selection"].get("MAE_moyenne_saisons"),
                **{f"{k} test":vals["test"][k] for k in ["MAE","RMSE","R2"]},"n test":vals["test"]["n"]})
    st.dataframe(pd.DataFrame(scores),hide_index=True,width="stretch")
    st.image("figures/forecast_e2_comparaison.png")
    st.caption(e2["protocole"]["selection"])
    if 'robustesse_meteo' in e2:
        r=e2['robustesse_meteo']
        st.markdown("**Robustesse à la qualité de la prévision météo** (MAE test du modèle retenu)")
        st.dataframe(pd.DataFrame({'météo parfaite':{h:r['facteur_0.0'][h]['MAE'] for h in ['24','48']},
                                   'erreur normale':{h:r['facteur_1'][h]['MAE'] for h in ['24','48']},
                                   'erreur doublée':{h:r['facteur_2.0'][h]['MAE'] for h in ['24','48']}}).round(2).rename_axis('horizon'),width='stretch')
        st.caption(e2['protocole']['meteo_prevue']['nature'])
    st.markdown("**Intervalles à 90 %** réglés par niveau prévu sur les erreurs hors entraînement des 5 saisons :")
    st.dataframe(pd.DataFrame({h:{'couverture test':v['couverture_test'],'largeur moyenne (µg/m³)':v['largeur_moyenne_test'],
        'couverture par classe':', '.join(f'{c:.1%}' for c in v.get('couverture_par_classe',[]))} for h,v in e2["intervalles"].items()}).T,width="stretch")
    st.subheader("E3 · Dépassement horaire de 75 µg/m³")
    e3=json.loads(Path("resultats/E3_detection_pics.json").read_text(encoding="utf-8"))
    peak_rows=[]
    for h,models in e3["horizons"].items():
        for name,defs in models.items():
            m=defs["horaire"]
            peak_rows.append({"horizon":int(h),"modèle":noms_e2.get(name,name.replace('_',' ')),**{k:m.get(k) for k in ["precision","rappel","F1","exactitude_equilibree","MCC","ROC_AUC"]}})
    st.dataframe(pd.DataFrame(peak_rows),hide_index=True,width="stretch")
    st.caption(e3.get("mesures",""))
    if Path('resultats/E3_seuil15_journalier.json').exists():
        daily=json.loads(Path('resultats/E3_seuil15_journalier.json').read_text(encoding='utf-8'))
        st.subheader('E3 · Moyenne sur 24 heures et seuil de 15 µg/m³')
        rows=[]
        for h,models in daily['horizons'].items():
            for name,parts in models.items():
                rows.append({'horizon':h,'modèle':noms_e2.get(name,name.replace('_',' ')),**{k:parts['test'].get(k) for k in ['MAE','F1','exactitude_equilibree','MCC','ROC_AUC','prevalence']}})
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        st.caption(daily.get('mesures',daily['definition']))
    if Path('resultats/E4_complet.json').exists():
        complete=json.loads(Path('resultats/E4_complet.json').read_text(encoding='utf-8'))
        st.subheader('E4 · Historique des stations voisines : officiel, capteurs bruts ou calibrés')
        rows=[]
        for source,horizons in complete['resultats'].items():
            for h,targets in horizons.items():
                for target,scores in targets.items():
                    rows.append({'source':source,'horizon':h,'cible':target,**{k:scores.get(k) for k in ['n','MAE','RMSE','F1','MCC']}})
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        st.caption(complete['protocole'])

with t7:
    st.subheader("SHAP · Modèle retenu et candidats")
    st.caption("600 observations test par analyse. Les contributions décrivent le modèle; elles ne prouvent pas une causalité.")
    modele_shap=st.radio("Modèle expliqué",["XGBoost + météo simulée","Prophet (candidat)","XGBoost sans météo (candidat)"],horizontal=True)
    prefix={"XGBoost + météo simulée":f"forecast_shap_meteo_{horizon_vue}","Prophet (candidat)":f"forecast_shap_prophet_{horizon_vue}"}.get(modele_shap,"forecast_shap")
    st.caption("XGBoost : TreeExplainer exact (sans météo : +24 h seulement). Prophet : SHAP linéaire exact sur les régresseurs et bases de Fourier, reconstruction vérifiée.")
    for file in [prefix+"_summary.png",prefix+"_bar.png"]:
        if Path("figures",file).exists():
            st.image(str(Path("figures",file)))
    cas=st.selectbox("Explication individuelle",["faible","typique","eleve"])
    file=Path("figures",f"{prefix}_waterfall_{cas}.png")
    if file.exists():
        st.image(str(file))
