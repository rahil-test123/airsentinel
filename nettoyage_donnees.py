"""
Projet 31 — Agent Collecteur (partie de Zineb)
Nettoyage du jeu de données « Beijing Multi-Site Air Quality » (UCI, 2013-2017)
et simulation de capteurs bas coût pour l'agent Calibrateur.

Utilisation :
    python nettoyage_donnees.py --entree PRSA_Data_20130301-20170228 --sortie data

Le script produit :
    data/reference_clean.csv     12 stations officielles, nettoyées et complétées (pour Rahil)
    data/low_cost_raw.csv        4 capteurs bas coût simulés, mesures brutes (pour le Calibrateur)
    data/stations.csv            coordonnées GPS des 12 stations
    data/journal_nettoyage.json  ce qui a été corrigé, chiffré (pour le rapport)
"""

import argparse
import glob
import json
import os
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42

# Coordonnées des 12 stations (Tsokov et al., 2022, Table 1)
STATIONS = {
    "Aotizhongxin": (39.982, 116.397), "Changping": (40.217, 116.230),
    "Dingling": (40.292, 116.220), "Dongsi": (39.929, 116.417),
    "Guanyuan": (39.929, 116.339), "Gucheng": (39.914, 116.184),
    "Huairou": (40.328, 116.628), "Nongzhanguan": (39.937, 116.461),
    "Shunyi": (40.127, 116.655), "Tiantan": (39.886, 116.407),
    "Wanliu": (39.987, 116.287), "Wanshouxigong": (39.878, 116.352),
}
URBAINES = {"Aotizhongxin", "Dongsi", "Guanyuan", "Nongzhanguan", "Tiantan",
            "Wanliu", "Wanshouxigong", "Gucheng"}

POLLUANTS = ["pm25", "pm10", "so2", "no2", "co", "o3"]
METEO = ["temperature", "pressure", "dewpoint", "rain", "wind_speed"]

journal = {}
VERSION_NETTOYAGE = 'causal_v2_2026-12-01'
FLAGS_PM25 = {0: 'mesure', 1: 'estimation_spatiale', 2: 'derniere_valeur_connue'}
# Plages fixes déjà utilisées par verifier_donnees.py, indépendantes du dataset.
MAX_ESTIMATION = {'pm25': 1000, 'pm10': 1000, 'so2': 600, 'no2': 400,
                  'co': 10001, 'o3': 500, 'rain': 100, 'wind_speed': 60}


# ---------------------------------------------------------------------------
# 1. Chargement
# ---------------------------------------------------------------------------
def charger(dossier):
    fichiers = sorted(glob.glob(os.path.join(dossier, "*.csv")))
    assert len(fichiers) == 12, f"12 fichiers attendus, {len(fichiers)} trouvés"
    df = pd.concat([pd.read_csv(f) for f in fichiers], ignore_index=True)
    df = df.rename(columns={
        "PM2.5": "pm25", "PM10": "pm10", "SO2": "so2", "NO2": "no2", "CO": "co",
        "O3": "o3", "TEMP": "temperature", "PRES": "pressure", "DEWP": "dewpoint",
        "RAIN": "rain", "wd": "wind_dir", "WSPM": "wind_speed",
    })
    # Heure locale de Pékin (UTC+8) : on la garde, elle porte les cycles de trafic.
    df["timestamp"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.drop(columns=["No", "year", "month", "day", "hour"])
    df["wind_speed"] = df["wind_speed"] * 3.6  # m/s -> km/h
    df = df.sort_values(["station", "timestamp"]).reset_index(drop=True)

    # Contrôle : une ligne par station et par heure, sans trou ni doublon
    attendu = pd.date_range(df.timestamp.min(), df.timestamp.max(), freq="h")
    assert not df.duplicated(["station", "timestamp"]).any(), "doublons"
    assert (df.groupby("station").size() == len(attendu)).all(), "heures manquantes"
    journal["lignes"] = len(df)
    journal["periode"] = [str(df.timestamp.min()), str(df.timestamp.max())]
    journal["manquants_avant_%"] = (df[POLLUANTS + METEO].isna().mean() * 100).round(2).to_dict()
    return df


# ---------------------------------------------------------------------------
# 2. Valeurs aberrantes
# ---------------------------------------------------------------------------
def en_large(df, col):
    return df.pivot(index="timestamp", columns="station", values=col)


def vers_long(w, df):
    """Remet un tableau (heures x stations) dans l'ordre des lignes de df."""
    long = (w.rename_axis(index="timestamp", columns="station").reset_index()
            .melt(id_vars="timestamp", var_name="station", value_name="v")
            .set_index(["timestamp", "station"])["v"])
    return long.reindex(pd.MultiIndex.from_frame(df[["timestamp", "station"]])).values


def retirer_aberrants(df):
    ab = {}

    # 2a. Valeurs plafond de l'appareil (999) et valeurs physiquement impossibles
    for col, seuil in [("pm25", 999), ("pm10", 999), ("o3", 500)]:
        m = df[col] >= seuil
        ab[f"{col}_plafond_ou_impossible"] = int(m.sum())
        df.loc[m, col] = np.nan

    # 2b. Pics isolés : très au-dessus des heures voisines ET des autres stations.
    #     Le double critère protège les vrais épisodes (smog, feux d'artifice),
    #     qui touchent toute la ville et durent plusieurs heures.
    for col in ["pm25", "pm10"]:
        w = en_large(df, col)
        med_temps = w.shift(1).rolling(6, min_periods=3).median()
        autres = pd.DataFrame({s: w.drop(columns=s).median(axis=1) for s in w.columns})
        pic = (w > 4 * med_temps) & (w - med_temps > 150) & (w > 3 * autres)
        ab[f"{col}_pics_isoles"] = int(pic.sum().sum())
        w = w.mask(pic)
        df[col] = vers_long(w, df)

    # 2c. Capteur bloqué : même valeur PM2.5 pendant 12 h ou plus (hors air très propre)
    g = (df["pm25"] != df.groupby("station")["pm25"].shift()).cumsum()
    duree = df.groupby([df['station'], g]).cumcount() + 1
    bloque = (duree >= 12) & (df["pm25"] > 10)
    ab["pm25_valeurs_bloquees"] = int(bloque.sum())
    df.loc[bloque, "pm25"] = np.nan

    # 2d. PM2.5 nettement supérieur au PM10 : impossible physiquement.
    #     PM2.5 est notre cible et l'appareil le plus fiable : on écarte le PM10.
    incoherent = df["pm25"] > 1.2 * df["pm10"] + 5
    ab["pm10_incoherent_avec_pm25"] = int(incoherent.sum())
    df.loc[incoherent, "pm10"] = np.nan

    journal["aberrants_retires"] = ab
    return df


# ---------------------------------------------------------------------------
# 3. Valeurs manquantes
# ---------------------------------------------------------------------------
def completer_serie(df, col, flag=False):
    """Complétion causale : autres stations à t, puis dernière valeur connue.

    Le rapport est estimé sur les 30 jours strictement antérieurs. Pour les
    températures signées, un écart additif remplace le rapport instable à zéro.
    Sans station disponible ni passé connu, la valeur demeure manquante.
    """
    w = en_large(df, col)
    manquant = w.isna()
    ville = w.median(axis=1)
    autres = pd.DataFrame({s: w.drop(columns=s).median(axis=1) for s in w.columns})
    if col in {'temperature', 'dewpoint'}:
        ecart = w.sub(ville, axis=0).rolling('30D', min_periods=48).median().shift(1)
        ecart = ecart.ffill().fillna(0.0)
        spatial = autres + ecart
    else:
        denominateur = ville.where(ville.abs() > 1e-12)
        ratios = w.div(denominateur, axis=0).replace([np.inf, -np.inf], np.nan)
        rapport = ratios.rolling('30D', min_periods=48).median().shift(1).ffill().fillna(1.0)
        spatial = autres * rapport
    if col in MAX_ESTIMATION:
        # Une estimation hors plage est indisponible; on utilise le passé connu.
        invalides = spatial.gt(MAX_ESTIMATION[col]) & manquant
        journal.setdefault('estimations_spatiales_hors_plage', {})[col] = int(invalides.sum().sum())
        spatial = spatial.mask(invalides)
    estimation = w.fillna(spatial)
    resultat = estimation.ffill()
    if col in POLLUANTS or col in {'rain', 'wind_speed', 'pressure'}:
        resultat = resultat.clip(lower=0)

    if flag:
        f = pd.DataFrame(0, index=w.index, columns=w.columns, dtype='Int8')
        f[manquant & spatial.notna()] = 1
        f[manquant & spatial.isna() & resultat.notna()] = 2
        f[resultat.isna()] = pd.NA
        df[f"{col}_flag"] = pd.array(vers_long(f, df), dtype='Int8')

    df[col] = vers_long(resultat, df)
    return df


def completer(df):
    for col in POLLUANTS:
        df = completer_serie(df, col, flag=(col == "pm25"))
    for col in METEO:
        df = completer_serie(df, col)
    # Direction du vent (texte) : valeur précédente, sinon la plus fréquente en ville à cette heure
    df["wind_dir"] = df.groupby("station")["wind_dir"].transform(lambda s: s.ffill(limit=3))
    mode_ville = df.groupby("timestamp")["wind_dir"].agg(
        lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    df["wind_dir"] = df["wind_dir"].fillna(df["timestamp"].map(mode_ville))
    df["wind_dir"] = df.groupby("station")["wind_dir"].transform(lambda s: s.ffill())
    df["rain"] = df["rain"].clip(lower=0)
    df[POLLUANTS] = df[POLLUANTS].clip(lower=0)
    journal["pm25_origine_%"] = (df["pm25_flag"].value_counts(normalize=True) * 100).round(2).rename(FLAGS_PM25).to_dict()
    journal['pm25_flag_codes'] = FLAGS_PM25
    journal['version_nettoyage'] = VERSION_NETTOYAGE
    journal['causalite'] = 'Sources <=t uniquement; estimation spatiale à t puis report de la dernière valeur connue; statistiques strictement passées.'
    journal['meteo_signee'] = 'Température et point de rosée : écart spatial additif passé, valeurs négatives conservées.'
    journal['controle_estimations'] = 'Estimations spatiales hors des plages fixes du vérificateur rejetées, puis repli sur la dernière valeur connue; aucune borne estimée sur le futur.'
    return df


# ---------------------------------------------------------------------------
# 4. Variables ajoutées
# ---------------------------------------------------------------------------
def enrichir(df):
    # Humidité relative (formule de Magnus) à partir de la température et du point de rosée
    a, b = 17.625, 243.04
    T, Td = df["temperature"], df["dewpoint"]
    df["humidity"] = (100 * np.exp(a * Td / (b + Td)) / np.exp(a * T / (b + T))).clip(0, 100).round(1)
    df["lat"] = df["station"].map(lambda s: STATIONS[s][0])
    df["lon"] = df["station"].map(lambda s: STATIONS[s][1])
    df["zone"] = np.where(df["station"].isin(URBAINES), "urbaine", "periurbaine")
    df["hour"] = df.timestamp.dt.hour
    df["dayofweek"] = df.timestamp.dt.day_of_week
    df["month"] = df.timestamp.dt.month
    # Même découpage pour toute l'équipe : 3 ans d'entraînement, 1 an de test
    df["split"] = np.where(df.timestamp < "2016-03-01", "train", "test")
    # Pic = moyenne glissante 24 h au-dessus de la norme journalière chinoise (75 µg/m3)
    moy24 = df.groupby("station")["pm25"].transform(lambda s: s.rolling(24, min_periods=1).mean())
    df["pm25_24h_mean"] = moy24.round(1)
    df["peak"] = (moy24 > 75).astype(int)
    return df


# ---------------------------------------------------------------------------
# 5. Capteurs bas coût simulés
# ---------------------------------------------------------------------------
CAPTEURS = [
    # id, station de référence voisine, gain, décalage, dérive/an, panne simulée
    ("LC_Dongsi", "Dongsi", 1.25, 2.0, 0.02, None),
    ("LC_Guanyuan", "Guanyuan", 1.35, 3.0, 0.03, "derive"),
    ("LC_Wanliu", "Wanliu", 1.15, 1.0, 0.01, None),
    ("LC_Changping", "Changping", 1.30, 2.5, 0.05, "bloque"),
]

# Paramètres physiques propres à chaque capteur (version 3 de la simulation).
# kappa : sensibilité à l'humidité ; gamma : réponse non linéaire à forte concentration ;
# beta_t : dérive avec la température (par °C autour de 15 °C).
# Le modèle d'erreur est volontairement DIFFÉRENT de la correction apprise par le
# Calibrateur : la calibration ne peut pas retrouver la formule exacte.
PHYSIQUE = {
    "LC_Dongsi": {"kappa": 0.09, "gamma": 0.95, "beta_t": 0.003},
    "LC_Guanyuan": {"kappa": 0.12, "gamma": 0.93, "beta_t": -0.002},
    "LC_Wanliu": {"kappa": 0.08, "gamma": 0.97, "beta_t": 0.004},
    "LC_Changping": {"kappa": 0.11, "gamma": 0.94, "beta_t": -0.003},
}
SEUIL_HUMIDITE = 0.35   # en dessous, les particules ne grossissent presque pas


def erreur_capteur(vrai, humidite, temperature, kappa, gamma, beta_t, gain):
    """Réponse simulée d'un capteur optique bas coût (sans bruit ni dérive) :
    - croissance hygroscopique au-delà de 35 % d'humidité, de plus en plus forte vers la saturation ;
    - réponse sous-linéaire aux fortes concentrations (coïncidence des particules dans le faisceau) ;
    - légère sensibilité à la température ;
    - surestimation globale (gain)."""
    rh = (np.asarray(humidite, dtype=float) / 100).clip(0, 0.95)
    hygro = 1 + kappa * np.clip(rh - SEUIL_HUMIDITE, 0, None) ** 1.3 / (1 - rh)
    c = np.clip(np.asarray(vrai, dtype=float), 0, None)
    non_lin = (np.maximum(c, 1) / 50) ** (gamma - 1)
    temp = 1 + beta_t * (np.asarray(temperature, dtype=float) - 15)
    return c * gain * hygro * non_lin * temp


def simuler_bas_cout(ref):
    """Modèle d'erreur des capteurs optiques bas coût (type PurpleAir) :
    - surestimation globale (gain > 1) et petit décalage ;
    - gonflement par l'humidité : les gouttelettes sont comptées comme des particules ;
    - dérive lente du capteur qui vieillit ;
    - bruit de mesure, pannes et trous de transmission.
    Le Calibrateur devra retrouver la valeur de la station de référence."""
    rng = np.random.default_rng(SEED)
    lignes = []
    for cid, st, gain, off, derive, panne in CAPTEURS:
        r = ref[ref.station == st].sort_values("timestamp").reset_index(drop=True)
        n = len(r)
        annees = (r.timestamp - r.timestamp.min()).dt.days / 365.25
        brut = erreur_capteur(r["pm25"].values, r["humidity"].values, r["temperature"].values,
                              gain=gain, **PHYSIQUE[cid]) * (1 + derive * annees.values)
        brut = brut * rng.lognormal(0, 0.10, n) + off + rng.normal(0, 2.5, n)
        fault = np.zeros(n, dtype=int)

        if panne == "derive":  # le capteur s'encrasse 3 semaines : +60 %
            i0 = r.index[r.timestamp == "2016-06-01"][0]
            fault[i0:i0 + 21 * 24] = 1
            brut[i0:i0 + 21 * 24] *= 1.6
        if panne == "bloque":  # le capteur renvoie la même valeur 3 jours
            i0 = r.index[r.timestamp == "2015-11-10"][0]
            fault[i0:i0 + 72] = 2
            brut[i0:i0 + 72] = round(brut[i0], 1)

        brut = np.clip(brut, 0, None)
        # Trous : 3 % d'heures perdues au hasard + 2 coupures de 2 à 5 jours
        trou = rng.random(n) < 0.03
        for _ in range(2):
            d = int(rng.integers(48, 120)); i = int(rng.integers(0, n - d))
            trou[i:i + d] = True
        brut[trou] = np.nan

        dlat, dlon = rng.uniform(-0.004, 0.004, 2)  # posé à quelques centaines de mètres
        lignes.append(pd.DataFrame({
            "timestamp": r.timestamp, "sensor_id": cid, "sensor_type": "low_cost",
            "station_ref": st, "lat": round(STATIONS[st][0] + dlat, 4),
            "lon": round(STATIONS[st][1] + dlon, 4), "pm25_raw": np.round(brut, 1),
            "temperature": r["temperature"].round(1), "humidity": r["humidity"],
            "split": r["split"], "sim_fault": fault,
        }))
    lc = pd.concat(lignes, ignore_index=True)
    journal["bas_cout"] = {
        "capteurs": [c[0] for c in CAPTEURS],
        "manquants_%": round(lc.pm25_raw.isna().mean() * 100, 2),
        "version_simulation": "v3_modele_independant",
        "modele": "pm25 x gain x [1 + kappa x max(HR-0,35 ; 0)^1,3 / (1-HR)] x (C/50)^(gamma-1) x [1 + beta_t x (T-15)] x (1 + derive x annees) x bruit + decalage",
        "parametres": {c[0]: {"gain": c[2], "decalage": c[3], "derive_par_an": c[4], "panne": c[5], **PHYSIQUE[c[0]]} for c in CAPTEURS},
    }
    return lc


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entree", default="PRSA_Data_20130301-20170228")
    p.add_argument("--sortie", default="data")
    a = p.parse_args()
    os.makedirs(a.sortie, exist_ok=True)
    journal.clear()
    journal['source_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(Path(a.entree).glob('*.csv'))}

    df = charger(a.entree)
    brut_pm25 = df[["station", "timestamp", "pm25"]].rename(columns={"pm25": "pm25_raw"})
    df = retirer_aberrants(df)
    df = completer(df)
    manque = df[POLLUANTS + METEO + ['wind_dir', 'pm25_flag']].isna().sum()
    if manque.any():
        raise ValueError('Complétion causale impossible sans passé ni source contemporaine : '
                         + str(manque[manque > 0].to_dict()))
    df = enrichir(df)
    df = df.merge(brut_pm25, on=["station", "timestamp"])
    df["sensor_id"] = df["station"]
    df["sensor_type"] = "reference"

    colonnes = ["timestamp", "station", "sensor_id", "sensor_type", "zone", "lat", "lon",
                "pm25", "pm25_raw", "pm25_flag", "pm25_24h_mean", "peak",
                "pm10", "so2", "no2", "co", "o3",
                "temperature", "humidity", "dewpoint", "pressure", "rain", "wind_speed", "wind_dir",
                "hour", "dayofweek", "month", "split"]
    df = df[colonnes]
    for c in ["pm25", "pm10", "so2", "no2", "co", "o3", "temperature", "dewpoint", "pressure", "rain", "wind_speed"]:
        df[c] = df[c].round(1)

    lc = simuler_bas_cout(df)

    # Fins de ligne fixées (CRLF) : mêmes octets, donc même empreinte SHA-256, sous Windows et Linux.
    df.to_csv(os.path.join(a.sortie, "reference_clean.csv"), index=False, lineterminator="\r\n")
    lc.to_csv(os.path.join(a.sortie, "low_cost_raw.csv"), index=False, lineterminator="\r\n")
    pd.DataFrame([(s, la, lo, "urbaine" if s in URBAINES else "periurbaine")
                  for s, (la, lo) in STATIONS.items()],
                 columns=["station", "lat", "lon", "zone"]).to_csv(
        os.path.join(a.sortie, "stations.csv"), index=False)
    journal["manquants_apres_%"] = (df[POLLUANTS + METEO + ["wind_dir"]].isna().mean() * 100).round(2).to_dict()
    with open(os.path.join(a.sortie, "journal_nettoyage.json"), "w", encoding="utf-8", newline="\r\n") as f:
        json.dump(journal, f, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(journal, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
