"""
Projet 31 — Vérification des fichiers produits par nettoyage_donnees.py
Utilisation : python verifier_donnees.py --donnees data
Chaque ligne affiche OK ou ERREUR. Tout doit être OK avant d'envoyer les fichiers à Rahil.
"""
import argparse
import numpy as np
import pandas as pd
import sys

p = argparse.ArgumentParser(); p.add_argument("--donnees", default="data"); a = p.parse_args()
d = pd.read_csv(f"{a.donnees}/reference_clean.csv", parse_dates=["timestamp"])
lc = pd.read_csv(f"{a.donnees}/low_cost_raw.csv", parse_dates=["timestamp"])
erreurs = 0


def ok(cond, msg):
    global erreurs
    print(("OK      " if cond else "ERREUR  ") + msg)
    erreurs += 0 if cond else 1


print("=== Stations de référence ===")
ok(len(d) == 12 * 35064, f"{len(d)} lignes (12 stations x 35 064 heures)")
ok(not d.duplicated(["station", "timestamp"]).any(), "aucun doublon station/heure")
manq = d.drop(columns=["pm25_raw"]).isna().sum().sum()
ok(manq == 0, f"aucune valeur manquante dans les colonnes utiles ({manq})")
f0 = d.pm25_flag == 0
ok(np.allclose(d.loc[f0, "pm25"], d.loc[f0, "pm25_raw"]), "les mesures d'origine (flag 0) sont inchangées")
for c, lo, hi in [("pm25", 0, 1000), ("pm10", 0, 1000), ("so2", 0, 600), ("no2", 0, 400), ("co", 0, 10001),
                  ("o3", 0, 500), ("humidity", 0, 100), ("temperature", -25, 45), ("wind_speed", 0, 60), ("rain", 0, 100)]:
    ok(d[c].between(lo, hi).all(), f"{c} entre {lo} et {hi} (min {d[c].min()}, max {d[c].max()})")
coh = (d.pm25 <= 1.2 * d.pm10 + 5.5).mean()
ok(coh > 0.99, f"PM2.5 cohérent avec PM10 sur {coh:.2%} des heures")
ok(set(d.split) == {"train", "test"} and d[d.split == "train"].timestamp.max() < d[d.split == "test"].timestamp.min(),
   "découpage train (mars 2013 - fév. 2016) / test (mars 2016 - fév. 2017) sans chevauchement")
print(f"        origine du PM2.5 : {d.pm25_flag.value_counts(normalize=True).mul(100).round(2).to_dict()}"
      "  (0 mesuré, 1 estimation spatiale, 2 dernière valeur connue)")
ok(set(d.pm25_flag.unique()).issubset({0, 1, 2}), 'codes de provenance causale : 0, 1 ou 2')
ok(np.isfinite(d.select_dtypes(include='number').drop(columns=['pm25_raw']).to_numpy()).all(),
   'aucune valeur infinie dans les colonnes numériques utiles')
print(f"        heures en pic (moyenne 24 h > 75 µg/m3) : {d.peak.mean():.1%}")

print("\n=== Capteurs bas coût simulés ===")
ok(lc.sensor_id.nunique() == 4 and (lc.groupby("sensor_id").size() == 35064).all(), "4 capteurs x 35 064 heures")
m = lc.merge(d[["timestamp", "station", "pm25"]], left_on=["timestamp", "station_ref"],
             right_on=["timestamp", "station"]).dropna(subset=["pm25_raw"])
for sid, g in m.groupby("sensor_id"):
    s = g[g.sim_fault == 0]
    r = s.pm25_raw.corr(s.pm25); ratio = np.median(s.pm25_raw / s.pm25.clip(lower=1))
    ok(0.80 < r < 0.98 and 1.05 < ratio < 1.8,
       f"{sid} : corrélation {r:.2f}, surestimation médiane x{ratio:.2f}, erreur brute {np.abs(s.pm25_raw - s.pm25).mean():.1f} µg/m3")
h = m[(m.sim_fault == 0) & (m.humidity > 85)]; s_ = m[(m.sim_fault == 0) & (m.humidity < 50)]
rh, rs = np.median(h.pm25_raw / h.pm25.clip(lower=1)), np.median(s_.pm25_raw / s_.pm25.clip(lower=1))
ok(rh > rs, f"effet de l'humidité visible : x{rh:.2f} si humidité > 85 %, x{rs:.2f} si < 50 %")
ok(lc.pm25_raw.isna().mean() < 0.06, f"trous réalistes : {lc.pm25_raw.isna().mean():.1%} d'heures manquantes")
ok((lc.sim_fault == 1).sum() > 0 and (lc.sim_fault == 2).sum() > 0, "pannes simulées présentes (dérive et capteur bloqué)")

print("\n" + ("TOUT EST OK : les fichiers peuvent être envoyés." if erreurs == 0 else f"{erreurs} ERREUR(S) À CORRIGER."))
sys.exit(1 if erreurs else 0)
