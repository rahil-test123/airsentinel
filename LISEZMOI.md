# Projet 31 — Données nettoyées, version causale v2 (Zineb / Rahil)

Source : *Beijing Multi-Site Air Quality*, UCI Machine Learning Repository (Chen, 2017), 12 stations officielles de Pékin, mesures horaires du 1er mars 2013 au 28 février 2017.

Tous les fichiers ont passé `verifier_donnees.py` sans erreur.

## Les fichiers

| Fichier | Contenu | Qui l'utilise |
|---|---|---|
| `data/reference_clean.csv` | 12 stations officielles, 420 768 lignes, nettoyées et complètes | **Rahil** (prévision) |
| `data/low_cost_raw.csv` | 4 capteurs bas coût **simulés** (simulation v3, modèle d’erreur indépendant), mesures brutes avec défauts ; le 5e capteur est dans `data/complet/` | Zineb (Calibrateur) |
| `data/stations.csv` | Nom, latitude, longitude et zone des 12 stations | Rahil (carte Streamlit) |
| `data/journal_nettoyage.json` | Tout ce qui a été corrigé, chiffré | Rapport |
| `figures/` | 5 graphiques de contrôle | Rapport |
| `nettoyage_donnees.py` | Le script qui produit tout ça | Zineb |
| `verifier_donnees.py` | Les contrôles automatiques | Les deux |

## Pour Rahil : comment démarrer

```python
import pandas as pd
df = pd.read_csv("data/reference_clean.csv", parse_dates=["timestamp"])
train = df[df.split == "train"]   # mars 2013 -> février 2016 (sélection des modèles : 5 saisons, voir forecasting/protocole.py)
test  = df[df.split == "test"]    # mars 2016 -> février 2017
```

- **Cible à prévoir** : `pm25` (complète, sans trou).
- **Pic** : `peak` = 1 quand la moyenne des 24 dernières heures dépasse 75 µg/m³ (norme journalière chinoise). Ce seuil remplace celui de l'OMS (15 µg/m³), dépassé 79 % du temps à Pékin.
- **Toujours utiliser la colonne `split`** : c'est le même découpage pour toute l'équipe. Jamais de découpage aléatoire.
- **À ne pas utiliser comme variables d'entrée** : `pm25_raw`, `pm25_flag`, `pm25_24h_mean`, `peak` (ils contiennent la cible ou des informations sur elle).
- Les décalages (valeur d'il y a 1 h, 24 h…) sont à créer **par station** : `df.groupby("station")["pm25"].shift(24)`.

## Colonnes de `reference_clean.csv`

| Colonne | Description | Unité |
|---|---|---|
| `timestamp` | Date et heure **locale de Pékin (UTC+8)**, pas de 1 h | — |
| `station`, `sensor_id` | Nom de la station (identiques ici) | — |
| `sensor_type` | Toujours `reference` dans ce fichier | — |
| `zone` | `urbaine` (8 stations) ou `periurbaine` (4) | — |
| `lat`, `lon` | Position de la station | degrés |
| `pm25` | PM2.5 nettoyé et complété — **la cible** | µg/m³ |
| `pm25_raw` | PM2.5 tel que mesuré (avec trous et aberrants) | µg/m³ |
| `pm25_flag` | 0 mesuré · 1 estimation spatiale à t · 2 dernière valeur connue | — |
| `pm25_24h_mean` | Moyenne glissante sur 24 h | µg/m³ |
| `peak` | 1 si `pm25_24h_mean` > 75 | 0/1 |
| `pm10`, `so2`, `no2`, `co`, `o3` | Autres polluants, nettoyés et complétés | µg/m³ |
| `temperature`, `dewpoint` | Température, point de rosée | °C |
| `humidity` | Humidité relative, calculée (formule de Magnus) | % |
| `pressure` | Pression | hPa |
| `rain` | Pluie | mm |
| `wind_speed` | Vitesse du vent (convertie de m/s) | km/h |
| `wind_dir` | Direction du vent (16 secteurs : N, NNE…) | — |
| `hour`, `dayofweek`, `month` | Heure locale, jour (0 = lundi), mois | — |
| `split` | `train` ou `test` | — |

## Colonnes de `low_cost_raw.csv`

| Colonne | Description |
|---|---|
| `timestamp`, `sensor_id` | Heure locale, identifiant (`LC_Dongsi`, `LC_Guanyuan`, `LC_Wanliu`, `LC_Changping`) |
| `station_ref` | Station officielle voisine, qui sert de vérité au Calibrateur |
| `lat`, `lon` | Position du capteur (à quelques centaines de mètres de la station) |
| `pm25_raw` | PM2.5 mesuré par le capteur, **non corrigé**, avec 3,4 % de trous |
| `temperature`, `humidity` | Conditions au moment de la mesure |
| `split` | Même découpage que ci-dessus |
| `sim_fault` | 0 normal · 1 dérive simulée · 2 capteur bloqué. **Uniquement pour évaluer le Calibrateur, jamais comme variable d'entrée** |

## Ce qui a été fait (à reprendre dans le rapport)

1. **Contrôle de structure** : 12 stations × 35 064 heures, aucun doublon, aucune heure absente.
2. **Valeurs aberrantes retirées** : valeurs plafond de l'appareil (999) et ozone > 500 µg/m³ ; pics isolés (plus de 4 fois la médiane des six heures précédentes **et** 3 fois les autres stations, pour ne pas effacer les vrais épisodes de smog ou les feux d'artifice) ; PM10 inférieur au PM2.5, physiquement impossible.
3. **Complétion causale** : estimation spatiale à la même heure, ajustée sur les 30 jours strictement précédents; puis dernière valeur connue. Aucun futur. La météo signée utilise un écart additif et conserve les températures négatives. Les estimations hors plages fixes sont rejetées. Sans source à t ni passé connu, le script signale une impossibilité au lieu de fabriquer une valeur.
4. **Test apparié de complétion** : mêmes observations masquées avant calcul des paramètres, 24 trous par station et par durée. trous de 2 h : ancienne méthode MAE 9.55, méthode causale MAE 14.95 µg/m³, R² causal 0.887 ; trous de 24 h : ancienne méthode MAE 14.12, méthode causale MAE 14.24 µg/m³, R² causal 0.910. Les anciens chiffres 7,4 et 12,9 utilisent un protocole non fourni et ne sont pas directement comparables.
5. **Variables ajoutées** : humidité relative, coordonnées, zone, variables de temps, moyenne 24 h, indicateur de pic, découpage train/test.
6. **Capteurs bas coût simulés** : le jeu de données n'en contient pas. Quatre capteurs ont été simulés à côté de stations réelles, avec les défauts connus de ces capteurs : surestimation (×1,15 à ×1,35), gonflement par l'humidité, dérive lente, bruit, trous, plus deux pannes (encrassement de 3 semaines sur LC_Guanyuan, valeur bloquée 3 jours sur LC_Changping). **À annoncer clairement dans le rapport comme une simulation.**

## Refaire les fichiers

```bash
pip install pandas numpy
python nettoyage_donnees.py --entree PRSA_Data_20130301-20170228 --sortie data
python verifier_donnees.py --donnees data
```

Le résultat est identique à chaque exécution (graine aléatoire fixée à 42).

## Vérifier la causalité

`python scripts/auditer_nettoyage.py` compare les préfixes et perturbe le futur. Résultats dans `resultats/audit_nettoyage_causal.json`. Les 12 CSV UCI bruts sont nécessaires pour régénérer les données. Ils restent inchangés dans `PRSA_Data_20130301-20170228/`. Voir `CORRECTION_NETTOYAGE_CAUSAL.md`.
