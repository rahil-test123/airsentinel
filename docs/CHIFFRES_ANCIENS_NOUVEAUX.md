# Chiffres à mettre à jour (version v2 du 2 décembre → version finale)

Utiliser uniquement la colonne « Nouveau ». Pour la prévision, toujours présenter les deux
résultats ensemble : le résultat vérifiable sans météo prévue (50,12 / 57,33) et l’expérience
simulée avec météo prévue (32,42 / 37,66), en disant que la météo prévue est construite à
partir des observations futures bruitées.

## Calibration (E1)

| Élément | Ancien | Nouveau |
|---|---|---|
| Simulation des capteurs | Même forme que le modèle de calibration (circulaire) | v3 : modèle d’erreur physique indépendant |
| Méthode choisie | Linéaire + humidité | Polynomiale humidité + température |
| MAE sans correction (5 capteurs) | 46,10 | 41,77 |
| MAE méthode choisie (5 capteurs) | 6,87 | 8,08 |
| MAE XGBoost (5 capteurs) | 6,77 | 8,09 |
| MAE EPA (transfert) | 16,81 | 19,69 |
| Capteur jamais vu (nouveau test) | — | 12,7 (polynomiale) ; 12,3 (XGBoost) |
| Encrassement détecté | 95,2 % des heures, en 24 h | 96,6 %, en 17 h |
| Capteur bloqué détecté | 76,4 %, en 11 h | 76,4 %, en 11 h |
| Fausses alertes | 0,15 % | 0,24 % |
| Seuils du Calibrateur | Fixés à la main | Appris sur la validation (erreur tolérée 0,383 ; bande normale ×0,89–×1,12) |

## Prévision (E2)

| Élément | Ancien | Nouveau |
|---|---|---|
| **Résultat vérifiable** (sans météo prévue, XGBoost) | — | **MAE 50,12 (+24 h) / 57,33 (+48 h)** ; R² 0,22 / 0,04 |
| Modèle de l’expérience simulée | Prophet | XGBoost + météo prévue **simulée** (observations futures bruitées) |
| Sélection | Décembre 2015 – janvier 2016 | Moyenne de 5 saisons, puis ré-entraînement final |
| MAE +24 h (expérience simulée) | 51,67 | 32,42 |
| R² +24 h | 0,216 | 0,622 |
| MAE +48 h (expérience simulée) | 58,30 | 37,66 |
| R² +48 h | 0,035 | 0,540 |
| Persistance +24 h / +48 h | 57,65 / 72,99 | 57,65 / 72,99 (inchangé) |
| Couverture intervalles 90 % (+24 / +48) | 90,9 % / 93,3 % | 89,8 % / 91,3 % |
| Méthode des intervalles | Quantile de février 2016 | Par niveau prévu, erreurs des 5 saisons |
| Météo deux fois plus fausse (+24 / +48) | — | MAE 36,6 / 45,3 |
| Secours sans météo prévue | — | XGBoost, MAE 50,1 / 57,3, couverture 90,3 % / 90,4 % |
| Variables SHAP principales | Historique PM2.5 (Prophet) | Humidité et point de rosée prévus, point de rosée actuel, température prévue, pollution régionale, pluie prévue |

## Détection (E3, expérience avec météo simulée)

| Élément | Ancien | Nouveau |
|---|---|---|
| Mesures | Précision, rappel, F1 | + exactitude équilibrée, MCC, ROC-AUC, PR-AUC |
| Horaire 75, +24 h (modèle retenu) | F1 0,599 (Prophet) | F1 0,772 ; MCC 0,63 ; ROC-AUC 0,91 |
| Horaire 75, +48 h | F1 0,529 | MCC 0,55 ; ROC-AUC 0,87 |
| Moyenne 24 h à 15, +24 h | F1 0,94 (≈ règle triviale 0,939) | MCC 0,56 (règle triviale : 0) |
| Moyenne 24 h à 15, +48 h | F1 0,94, gain non établi | MCC 0,32 |

## Calibration utile à la prévision (E4, expérience avec météo simulée)

| Élément | Ancien | Nouveau |
|---|---|---|
| Bras comparés | Brut / calibré | Stations officielles / brut / calibré |
| MAE horaire +24 h | 55,99 brut → 52,54 calibré | 32,40 stations · 34,78 brut · 32,63 calibré |
| MAE horaire +48 h | 59,73 → 59,04 | 37,81 · 39,04 · 37,84 |
| MAE moyenne 24 h, +24 h | 41,37 → 32,29 | 20,42 · 25,85 · 20,87 |
| MAE moyenne 24 h, +48 h | 50,42 → 48,84 | 31,79 · 33,46 · 31,84 |

## Boucles agentiques (E5, 1 460 cycles par bras)

| Élément | Ancien (sans → avec boucles) | Nouveau (sans → avec boucles) |
|---|---|---|
| Conseils faux publiés | 275 → 0 | 275 → 0 |
| Mesures capteurs très fausses publiées | 254 → 79 | 226 → 38 |
| MAE capteurs publiés | 9,40 → 6,92 | 10,51 → 7,49 |
| Exclusions / recalibrations / réintégrations | 3 / 3 / 2 | 10 / 15 / 10 |
| Validations humaines demandées | 71 | 189 |

## Système

| Élément | Ancien | Nouveau |
|---|---|---|
| Validation humaine | Pause applicative SQLite | Pause native LangGraph (`interrupt`, `SqliteSaver`, `Command(resume)`) |
| Station voisine absente | Non prévu | Station officielle la plus proche (≤ 15 km) |
| Prévision météo absente | Non prévu | Modèle de secours sans météo prévue |
| Carte sans Internet | Fond vide | Plan hors ligne |
| Python 3.11 | Non vérifié | Reçu de 61 tests de l'archive transmise ; vérification locale finale : 65 tests réussis sous Windows / Python 3.13.5 |
| Stockage des modèles XGBoost | Pickle (dépend de la version) | Format JSON officiel XGBoost, empreintes vérifiées, XGBoost ≥ 3.2 exigé |
| Nombre de tests | 47 | 65 sous Windows, dont quatre contrôles supplémentaires pour la validation OpenAQ |

Le 4 décembre 2026, l'accès OpenAQ a été authentifié et 190 mesures horaires réelles
ont été téléchargées sur trois capteurs de Pékin. Les échantillons sont historiques
(2021, 2023 et 2025). Aucun capteur PM2.5 n'a été retourné dans le rayon de 25 km testé
à Casablanca. Cela ne prouve ni cinq appareils bas coût physiques ni six mois communs.
La présentation Spaces liée au README affiche encore les chiffres v2 : à actualiser.
