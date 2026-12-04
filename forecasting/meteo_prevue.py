"""Prévisions météorologiques utilisées par le Prévisionniste.

Pourquoi : la pollution de Pékin à 24-48 h dépend surtout de la météo À VENIR (arrivée
d'un front froid, changement de vent, pluie). Sans prévision météo, aucun modèle ne peut
anticiper ces changements : c'est ce qui limitait la prévision à +48 h.

En production, ces prévisions viennent d'un service météo (Open-Meteo, déjà utilisé par
le Collecteur en mode « données actuelles »). En rejeu historique 2013-2017, les archives
de prévisions de cette époque ne sont pas disponibles : on SIMULE donc des prévisions à
partir des observations futures auxquelles on ajoute des erreurs réalistes :
- une erreur régionale commune aux 12 stations, qui évolue lentement d'une émission à
  l'autre (une prévision ratée l'est pour toute la ville) ;
- une petite erreur propre à chaque station ;
- des erreurs plus fortes à +48 h qu'à +24 h.
Le niveau d'erreur est volontairement prudent et peut être doublé (`facteur`) pour
tester la robustesse. Les agents ne voient que la prévision émise à l'heure du cycle.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

HORIZONS = (24, 48)
VARIABLES = ['temperature', 'humidity', 'dewpoint', 'pressure', 'wind_speed', 'u', 'v']
# Écart-type de l'erreur à +24 h (unités : °C, %, °C, hPa, km/h, km/h, km/h).
ERREUR_24 = {'temperature': 2.0, 'humidity': 10.0, 'dewpoint': 2.0, 'pressure': 1.5,
             'wind_speed': 6.0, 'u': 6.0, 'v': 6.0}
FACTEUR_48 = 1.35          # erreur à +48 h = 1,35 x erreur à +24 h
FACTEUR_MOYENNE = 0.6      # l'erreur sur une moyenne de 24-48 h est plus faible
PART_STATION = 0.3         # part de l'erreur propre à chaque station
AUTOCORRELATION = 0.97     # corrélation horaire de l'erreur régionale entre émissions
ERREUR_PLUIE = 0.7         # écart-type log de l'erreur multiplicative sur le cumul de pluie
GRAINE = 2017
FICHIER = 'data/meteo_prevue.parquet'
WIND = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']


def composantes_vent(d):
    angle = d.wind_dir.map({s: i * 2 * np.pi / 16 for i, s in enumerate(WIND)})
    return d.wind_speed * np.sin(angle), d.wind_speed * np.cos(angle)


def noms(h):
    """Colonnes produites pour l'horizon h (valeur à t+h et moyenne sur ]t, t+h])."""
    return ([f'f{h}_{v}' for v in VARIABLES] + [f'm{h}_{v}' for v in VARIABLES] + [f'm{h}_rain_sum'])


def ar1(n, rng, rho=AUTOCORRELATION):
    z = rng.normal(size=n)
    e = np.empty(n)
    e[0] = z[0]
    s = np.sqrt(1 - rho ** 2)
    for i in range(1, n):
        e[i] = rho * e[i - 1] + s * z[i]
    return e


def simuler(ref, facteur=1.0, graine=GRAINE):
    """Prévisions émises à chaque heure t pour chaque station (colonnes de `noms`)."""
    d = ref[['timestamp', 'station', 'wind_dir', 'rain'] + VARIABLES[:5]].copy()
    d['timestamp'] = pd.to_datetime(d.timestamp)
    d = d.sort_values(['station', 'timestamp']).reset_index(drop=True)
    d['u'], d['v'] = composantes_vent(d)
    temps = np.sort(d.timestamp.unique())
    rng = np.random.default_rng(graine)
    # Erreurs régionales : une série AR(1) par variable et par horizon, sur les heures d'émission
    regional = {(h, v): ar1(len(temps), rng) for h in HORIZONS for v in VARIABLES + ['rain']}
    position = pd.Series(np.arange(len(temps)), index=pd.DatetimeIndex(temps))
    idx = position.reindex(d.timestamp).to_numpy()
    g = d.groupby('station', sort=False)
    out = d[['timestamp', 'station']].copy()
    for h in HORIZONS:
        k = facteur * (1 if h == 24 else FACTEUR_48)
        for v in VARIABLES:
            point = g[v].shift(-h)
            moyenne = g[v].transform(lambda s: s[::-1].rolling(h, min_periods=h).mean()[::-1].shift(-1))
            sigma = ERREUR_24[v] * k
            reg = regional[h, v][idx]
            local = rng.normal(size=len(d))
            erreur = sigma * (np.sqrt(1 - PART_STATION ** 2) * reg + PART_STATION * local)
            out[f'f{h}_{v}'] = point + erreur
            out[f'm{h}_{v}'] = moyenne + FACTEUR_MOYENNE * erreur
        pluie = g['rain'].transform(lambda s: s[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1))
        out[f'm{h}_rain_sum'] = pluie * np.exp(ERREUR_PLUIE * k * regional[h, 'rain'][idx] - (ERREUR_PLUIE * k) ** 2 / 2)
        for c in (f'f{h}_humidity', f'm{h}_humidity'):
            out[c] = out[c].clip(0, 100)
        for c in (f'f{h}_wind_speed', f'm{h}_wind_speed', f'm{h}_rain_sum'):
            out[c] = out[c].clip(lower=0)
    cols = [c for h in HORIZONS for c in noms(h)]
    out[cols] = out[cols].round(2).astype('float32')
    return out


def parametres(facteur=1.0):
    return {'facteur': facteur, 'erreur_24h': ERREUR_24, 'facteur_48h': FACTEUR_48,
            'facteur_moyenne': FACTEUR_MOYENNE, 'part_station': PART_STATION,
            'autocorrelation_horaire': AUTOCORRELATION, 'erreur_pluie_log': ERREUR_PLUIE, 'graine': GRAINE}


def generer(ref_csv='data/reference_clean.csv', sortie=FICHIER):
    ref = pd.read_csv(ref_csv, parse_dates=['timestamp'])
    prev = simuler(ref)
    Path(sortie).parent.mkdir(parents=True, exist_ok=True)
    prev.to_parquet(sortie, index=False, compression='zstd')
    Path(sortie).with_suffix('.json').write_text(json.dumps(
        {'nature': 'Prévisions météo SIMULÉES pour le rejeu historique : observations futures + erreurs réalistes',
         'parametres': parametres(), 'lignes': len(prev)}, ensure_ascii=False, indent=2), encoding='utf-8')
    return prev


def charger(chemin=FICHIER):
    return pd.read_parquet(chemin)


def pour_horizon(prev, h):
    """Colonnes de l'horizon h renommées de façon générique (mêmes noms pour les deux modèles)."""
    cols = noms(h)
    renom = {c: 'prev_' + c.split('_', 1)[1] if c.startswith('f') else 'prev_moy_' + c.split('_', 1)[1] for c in cols}
    return prev[['timestamp', 'station'] + cols].rename(columns=renom)


if __name__ == '__main__':
    p = generer()
    print(len(p), 'prévisions simulées écrites dans', FICHIER)
