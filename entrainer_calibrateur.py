"""
Projet 31 — Entraînement du Calibrateur et expérience E1 (Zineb)

    python entrainer_calibrateur.py

Produit :
    models/calibrateur.joblib          modèles utilisés par l'agent en ligne
    data/low_cost_calibrated.csv       capteurs bas coût corrigés + fiabilité, heure par heure
    resultats/E1_calibration.json      tous les chiffres de l'expérience E1
    figures/6_E1_methodes.png, 7_avant_apres.png, 8_fiabilite.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agents.calibrateur import (AgentCalibrateur, METHODES, SEUIL_FIABILITE, ERREUR_MAX, scores)

os.makedirs("models", exist_ok=True); os.makedirs("resultats", exist_ok=True); os.makedirs("figures", exist_ok=True)

ref = pd.read_csv("data/reference_clean.csv", parse_dates=["timestamp"], usecols=["timestamp", "station", "pm25"])
lc = pd.read_csv("data/low_cost_raw.csv", parse_dates=["timestamp"])
paires = lc.merge(ref, left_on=["timestamp", "station_ref"], right_on=["timestamp", "station"], how="left")
paires = paires.drop(columns="station").sort_values(["sensor_id", "timestamp"]).reset_index(drop=True)
verite = paires.pop("sim_fault")   # vérité de la simulation : sert UNIQUEMENT à évaluer

# 1. Entraînement : l'agent compare les méthodes et choisit la meilleure
agent = AgentCalibrateur().entrainer(paires)
agent.sauver("models/calibrateur.joblib")
from forecasting.stockage import ecrire_provenance
ecrire_provenance("models/calibrateur_provenance.json", "models/calibrateur.joblib",
                  ["data/reference_clean.csv", "data/low_cost_raw.csv"], "entrainer_calibrateur.py",
                  simulation="v3_modele_independant (journal_nettoyage.json)", methode_choisie=agent.methode,
                  erreur_max_apprise=agent.erreur_max, bandes=agent.bandes,
                  selection_validation="2015-09-01 au 2016-02-29", reentrainement="split=train : 2013-03-01 au 2016-02-29",
                  test="2016-03-01 au 2017-02-28", commande="python entrainer_calibrateur.py")
print("Méthode choisie par l'agent :", agent.methode, "| seuil de fiabilité appris : erreur_max =", agent.erreur_max)
print("Validation (sept. 2015 - fév. 2016) :", json.dumps(agent.comparaison, indent=1))

# 2. Expérience E1 sur la période de test, hors pannes simulées
test = paires[(paires.split == "test") & paires.pm25_raw.notna() & (verite == 0)]
E1, par_capteur = {}, {}
for m in METHODES:
    a = agent if m == agent.methode else AgentCalibrateur().entrainer(paires, forcer_methode=m)
    p = test["pm25_raw"] if m == "aucune" else a.corriger(test, avec_recal=False)
    E1[m] = scores(test["pm25"].values, p.values)
    if m == agent.methode:
        for cid, idx in test.groupby("sensor_id").groups.items():
            par_capteur[cid] = scores(test.loc[idx, "pm25"].values, p.loc[idx].values)
print("E1 test :", json.dumps(E1, indent=1))

# 3. Correction et fiabilité heure par heure sur toute la période
#    (même calcul que l'agent en ligne, fait d'un coup pour aller vite)
paires["pm25_cal"] = agent.corriger(paires, avec_recal=False)
err = (paires.pm25_cal - paires.pm25).abs() / paires.pm25.clip(lower=10)
g = paires.groupby("sensor_id")
med = err.groupby(paires.sensor_id).transform(lambda s: s.rolling(48, min_periods=12).median())
bloque = g["pm25_raw"].transform(lambda s: s.rolling(6, min_periods=6).apply(lambda x: float(np.ptp(x) == 0), raw=True)).eq(1)
paires["reliability"] = (1 - med / agent.erreur_max).clip(0, 1).round(2)
paires.loc[bloque, "reliability"] = 0.0
alerte = paires["reliability"] < SEUIL_FIABILITE

# Détection des pannes simulées : on laisse 24 h à l'agent pour réagir
panne = verite > 0
debut = panne & ~panne.groupby(paires.sensor_id).shift(24, fill_value=False)
detect = {}
for k, nom in [(1, "derive_LC_Guanyuan"), (2, "bloque_LC_Changping")]:
    zone = (verite == k)
    t0 = paires.loc[zone, "timestamp"].min()
    premier = paires.loc[zone & alerte, "timestamp"].min()
    detect[nom] = {"heures_de_panne": int(zone.sum()),
                   "part_heures_detectees": round(float(alerte[zone].mean()), 3),
                   "delai_detection_h": None if pd.isna(premier) else int((premier - t0) / pd.Timedelta(hours=1))}
normal = (verite == 0) & paires.reliability.notna()
detect["fausses_alertes_hors_panne"] = round(float(alerte[normal].mean()), 4)
print("Détection des pannes :", detect)

out = paires[["timestamp", "sensor_id", "station_ref", "lat", "lon", "pm25_raw", "pm25_cal", "reliability",
              "temperature", "humidity", "split"]]
out.to_csv("data/low_cost_calibrated.csv", index=False, lineterminator="\r\n")
json.dump({"methode_choisie": agent.methode, "erreur_max_apprise": agent.erreur_max, "validation": agent.comparaison, "E1_test": E1,
           "E1_par_capteur": par_capteur, "detection_pannes": detect},
          open("resultats/E1_calibration.json", "w"), ensure_ascii=False, indent=2)

# 4. Figures pour le rapport
plt.rcParams.update({"font.family": "Inter", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#B8BDCB", "axes.labelcolor": "#5E6476", "xtick.color": "#5E6476",
                     "ytick.color": "#5E6476", "axes.grid": True, "grid.color": "#ECEEF3", "axes.axisbelow": True,
                     "figure.dpi": 160, "axes.titleweight": "bold", "axes.titlesize": 12.5,
                     "axes.titlelocation": "left", "axes.titlecolor": "#1C2033"})
IND, COR, GRY, INK = "#5457D6", "#E2603A", "#B8BDCB", "#1C2033"
noms = {"aucune": "Aucune correction", "lineaire_simple": "Linéaire simple",
        "lineaire_humidite": "Linéaire + humidité", "polynomiale_humidite": "Polynomiale + humidité",
        "xgboost": "XGBoost"}

fig, ax = plt.subplots(figsize=(7.2, 3.0))
ordre = sorted(E1, key=lambda m: -E1[m]["MAE"])
ax.barh([noms[m] for m in ordre], [E1[m]["MAE"] for m in ordre],
        color=[IND if m == agent.methode else GRY for m in ordre], height=0.6)
for i, m in enumerate(ordre):
    ax.text(E1[m]["MAE"] + 0.6, i, f"{E1[m]['MAE']:.1f} µg/m³  (R² {E1[m]['R2']:.2f})", va="center", fontsize=9.5, color=INK)
ax.set_xlim(0, max(v["MAE"] for v in E1.values()) * 1.45); ax.grid(axis="y", visible=False)
ax.set_xlabel("Erreur moyenne face à la station (µg/m³)")
ax.set_title(f"E1 : la correction divise l'erreur par {E1['aucune']['MAE'] / E1[agent.methode]['MAE']:.0f}")
fig.tight_layout(); fig.savefig("figures/6_E1_methodes.png"); plt.close()

s = test[test.sensor_id == "LC_Dongsi"].sample(4000, random_state=1)
pc = agent.corriger(s, avec_recal=False)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True)
for ax, y, t in [(axs[0], s.pm25_raw, "Avant correction"), (axs[1], pc, "Après correction")]:
    ax.scatter(s.pm25, y, s=5, alpha=.45, color=IND, linewidths=0)
    ax.plot([0, 500], [0, 500], color=INK, lw=1, ls="--"); ax.set_xlim(0, 500); ax.set_ylim(0, 800)
    ax.set_title(t, fontsize=11.5); ax.set_xlabel("Station officielle (µg/m³)")
axs[0].set_ylabel("Capteur LC_Dongsi (µg/m³)")
fig.tight_layout(); fig.savefig("figures/7_avant_apres.png"); plt.close()

z = paires[(paires.sensor_id == "LC_Guanyuan") & (paires.timestamp.between("2016-05-20", "2016-07-05"))]
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.axvspan(pd.Timestamp("2016-06-01"), pd.Timestamp("2016-06-22"), color=COR, alpha=.10, lw=0)
ax.plot(z.timestamp, z.reliability, color=IND, lw=1.8)
ax.axhline(SEUIL_FIABILITE, color=COR, lw=1.2, ls="--")
ax.text(pd.Timestamp("2016-05-20"), SEUIL_FIABILITE + 0.03, "seuil d'exclusion 0,5", color=COR, fontsize=9)
ax.text(pd.Timestamp("2016-06-08"), 0.25, "panne simulée", color=COR, fontsize=9)
ax.set_ylim(0, 1.05); ax.set_ylabel("Fiabilité (0 à 1)")
d = detect["derive_LC_Guanyuan"]
ax.set_title(f"Le Calibrateur repère la panne de LC_Guanyuan en {d['delai_detection_h']} h")
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig("figures/8_fiabilite.png"); plt.close()
print("Terminé.")
