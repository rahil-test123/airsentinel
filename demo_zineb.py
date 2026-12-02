"""
Projet 31 — Démonstration des agents Collecteur et Calibrateur (Zineb)

    python demo_zineb.py

Rejoue les données heure par heure sur 5 situations et affiche chaque décision.
Le journal complet est enregistré dans logs/journal_demo_zineb.json.
"""
import json
import os

import pandas as pd

from agents.calibrateur import AgentCalibrateur
from agents.collecteur import AgentCollecteur

os.makedirs("logs", exist_ok=True)
collecteur = AgentCollecteur("data")
calibrateur = AgentCalibrateur.charger("models/calibrateur.joblib")
journal_complet = []

COULEURS = {"surveillance": "\033[33m", "ok": "\033[32m", "exclusion": "\033[31m", "exclusion maintenue": "\033[31m", "signalement": "\033[33m", "re-collecte": "\033[33m",
            "recalibration": "\033[36m", "réintégration": "\033[32m", "pas de note": "\033[90m"}
FIN = "\033[0m"


def cycle(heure):
    """Un cycle = le Collecteur puis le Calibrateur (le Superviseur fera ce chaînage)."""
    etat = {"heure": pd.Timestamp(heure), "journal": []}
    etat = collecteur.run(etat)
    etat = calibrateur.run(etat)
    for e in etat["journal"]:
        c = COULEURS.get(e["decision"], "")
        cap = f" [{e['capteur']}]" if "capteur" in e else ""
        print(f"  {e['heure'][:16]}  {e['agent']:<11} {c}{e['decision']:<13}{FIN}{cap} {e['raison']}")
    journal_complet.extend(etat["journal"])
    return etat


def titre(t):
    calibrateur.reinitialiser()   # chaque situation repart d'une mémoire vide
    print(f"\n\033[1m=== {t} ===\033[0m")


titre("1. Situation normale")
cycle("2016-04-10 12:00")

titre("2. Capteur bloqué (LC_Changping renvoie la même valeur)")
for h in ["2015-11-10 03:00", "2015-11-10 18:00"]:
    cycle(h)

titre("3. Capteur hors ligne pendant 5 jours (LC_Dongsi) : re-collecte puis signalement")
cycle("2016-09-06 12:00")

titre("4. Panne brutale (LC_Guanyuan s'encrasse) : exclusion puis réintégration")
for h in ["2016-06-01 12:00", "2016-06-02 12:00", "2016-06-10 12:00", "2016-06-24 12:00"]:
    cycle(h)

titre("5. Test de robustesse : vieillissement progressif (+30 %) sur LC_Wanliu : écarté pendant la dérive, puis recalibré")
sauvegarde = collecteur.lc.copy()
# Injection volontaire, uniquement pour ce test : le capteur surestime de plus en plus,
# de 0 % le 20 septembre à +30 % le 30 septembre, puis reste à +30 %.
m = collecteur.lc.sensor_id == "LC_Wanliu"
avance = ((collecteur.lc.timestamp - pd.Timestamp("2016-09-20")) / pd.Timedelta(days=10)).clip(0, 1)
collecteur.lc.loc[m, "pm25_raw"] *= (1 + 0.30 * avance[m])
for h in ["2016-09-24 12:00", "2016-09-28 12:00", "2016-10-02 12:00", "2016-10-06 12:00"]:
    etat = cycle(h)
collecteur.lc = sauvegarde

with open("logs/journal_demo_zineb.json", "w", encoding="utf-8") as f:
    json.dump(journal_complet, f, ensure_ascii=False, indent=2)
print(f"\nJournal enregistré : logs/journal_demo_zineb.json ({len(journal_complet)} décisions)")
