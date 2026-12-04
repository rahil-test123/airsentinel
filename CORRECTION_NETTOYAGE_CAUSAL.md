# Correction du nettoyage et impact expérimental

> **Note (3 décembre 2026).** Ce document décrit la correction du nettoyage (toujours en vigueur).
> Les chiffres de modèles cités ici sont ceux de la version v2 ; les résultats actuels sont dans
> `resultats/` et dans `output/pdf/Rapport_Final_AirSentinel.pdf`.

Projet 31 - Rahil et Zineb - 1er décembre 2026. Branche codex/nettoyage-causal. L’ancienne livraison reste archivée intégralement.

## Corrections et preuves

Les cinq points du prompt ont été corrigés. Les valeurs météo négatives sont préservées, les rapports sont protégés à zéro, et les estimations spatiales hors plages fixes sont rejetées au profit du passé connu. Les fonctions de simulation, la graine 42, les colonnes, le split et le seuil 75 sont inchangés. Le code des agents, du Superviseur, de main.py, du script de calibration et des démos est conservé.

La recherche des méthodes interdites est vide. Les tests par préfixe et perturbation future passent sur les données réelles. Les anciens résultats sont dans resultats/historique/ et dans l’archive de sauvegarde.

## Complétion appariée

|   Trou h | Méthode   |    n |     MAE |    RMSE |     R2 |
|---------:|:----------|-----:|--------:|--------:|-------:|
|        2 | ancienne  |  576 |  9.5511 | 17.6017 | 0.9455 |
|        2 | causale   |  576 | 14.9542 | 25.3767 | 0.8868 |
|       24 | ancienne  | 6912 | 14.1223 | 26.9933 | 0.9143 |
|       24 | causale   | 6912 | 14.2412 | 27.673  | 0.9099 |

Test de la complétion uniquement. Les anciens chiffres 7.4 et 12.9 proviennent d’un protocole initial non fourni et restent indicatifs; la comparaison appariée exécutée ici est celle à retenir.

## Prévision : toutes les observations test

| Version   |   Horizon |      n |     MAE |    RMSE |     R² |
|:----------|----------:|-------:|--------:|--------:|-------:|
| avant     |        24 | 104544 | 51.6525 | 73.0802 | 0.2153 |
| causal    |        24 | 104544 | 51.6729 | 73.1055 | 0.2156 |
| avant     |        48 | 104544 | 58.2798 | 80.9938 | 0.0344 |
| causal    |        48 | 104544 | 58.3038 | 81.0136 | 0.035  |

Les modèles sont réentraînés avec les mêmes hyperparamètres et les mêmes partitions purgées. La sélection utilise uniquement la validation. Avant : {'24': 'Prophet', '48': 'Prophet'} ; après : {'24': 'Prophet', '48': 'Prophet'}.

## Prévision : mêmes cibles réellement mesurées dans les deux versions

|   Horizon | Version   |      n |     MAE |    RMSE |     R2 |   biais |
|----------:|:----------|-------:|--------:|--------:|-------:|--------:|
|        24 | avant     | 102172 | 51.8843 | 73.3623 | 0.2156 |  2.8093 |
|        24 | causal    | 102172 | 51.8837 | 73.3635 | 0.2155 |  2.817  |

Delta de MAE à +24 h : -0.00059 µg/m³ (-0.0011 %). Intervalle bootstrap hebdomadaire 95 % : [-0.022261491747450905, 0.02197032603889727]. Les flags sont ceux du timestamp cible t+h, pas ceux de l’origine t.

|   Horizon | Version   |      n |     MAE |    RMSE |     R2 |   biais |
|----------:|:----------|-------:|--------:|--------:|-------:|--------:|
|        48 | avant     | 102164 | 58.5214 | 81.2655 | 0.0357 |  4.7258 |
|        48 | causal    | 102164 | 58.5245 | 81.2599 | 0.0359 |  4.7304 |

Delta de MAE à +48 h : +0.00314 µg/m³ (+0.0054 %). Intervalle bootstrap hebdomadaire 95 % : [-0.011424054019178051, 0.018713017891049698]. Les flags sont ceux du timestamp cible t+h, pas ceux de l’origine t.

## Interprétation

La suppression de la connaissance du futur dégrade la complétion des trous courts dans le test apparié. La stabilité de la prévision doit être jugée sur les deltas réellement mesurés et leurs intervalles ci-dessus. Un faible pourcentage de valeurs complétées ne prouve pas un effet faible : les retards et glissements propagent ces valeurs à plusieurs origines.

## Calibration E1

| Version       | Méthode           |   MAE |   RMSE |     R2 |
|:--------------|:------------------|------:|-------:|-------:|
| initial_zineb | aucune            | 48.39 |  84.19 | -0.025 |
| initial_zineb | lineaire_simple   | 12.91 |  22.7  |  0.926 |
| initial_zineb | lineaire_humidite |  7.05 |  12.16 |  0.979 |
| initial_zineb | xgboost           |  6.9  |  12.23 |  0.978 |
| causal        | aucune            | 48.39 |  84.26 | -0.024 |
| causal        | lineaire_simple   | 12.93 |  22.7  |  0.926 |
| causal        | lineaire_humidite |  7.05 |  12.16 |  0.979 |
| causal        | xgboost           |  6.93 |  12.25 |  0.978 |

Le script original entrainer_calibrateur.py a été exécuté sans modification sur les nouvelles données. Les empreintes des données, du modèle et du script, ainsi que les dates de sélection et de réentraînement sur split=train, sont enregistrées dans models/calibrateur_provenance.json.

## Boucles E5 : comparaison annuelle avec les mêmes agents

2016-03-01 au 2017-02-28 18:00, pas de 6 h, 1460 cycles par configuration. Secours déterministe explicitement configuré pour isoler les boucles; aucun appel API.

| Version             | Configuration   |   cycles |   erreur_moyenne_valeurs_capteurs_publiees |   conseils_faux_publies |   redactions_par_cycle |   recalibrations |
|:--------------------|:----------------|---------:|-------------------------------------------:|------------------------:|-----------------------:|-----------------:|
| avant_agents_rahil  | sans_boucles    |     1460 |                                      10.23 |                     275 |                   1    |                0 |
| avant_agents_rahil  | avec_boucles    |     1460 |                                       7.13 |                       0 |                   1.19 |                1 |
| causal_agents_rahil | sans_boucles    |     1460 |                                      10.24 |                     275 |                   1    |                0 |
| causal_agents_rahil | avec_boucles    |     1460 |                                       7.14 |                       0 |                   1.19 |                1 |

Les chiffres initiaux de Zineb avec agents provisoires sont conservés séparément. Ils ne permettent pas d’isoler le seul effet du nettoyage. Les conseils de cette expérience annuelle sont déterministes et explicitement étiquetés; le LLM réel est vérifié séparément dans les tests d’intégration.

Le passage par la validation humaine automatique de démonstration concerne 67 cycles avant et 68 après correction. Les sorties ne sont donc pas strictement identiques; les faibles variations près des seuils sont conservées et signalées.

## Limites

Capteurs bas coût simulés; erreurs de complétion restantes; intervalles empiriques dépendants de la saison de calibration; validation sur un seul découpage historique; météorologie supposée disponible à t sans délai d’ingestion. Le contrat en ligne fenetre_ref demeure inchangé; E4 reste hors ligne. Aucun résultat ne constitue une preuve de causalité physique.

## Phrase de soutenance

« Nous avons rendu le nettoyage causal : chaque heure utilise uniquement les observations passées et celles des autres stations disponibles au même instant. »
