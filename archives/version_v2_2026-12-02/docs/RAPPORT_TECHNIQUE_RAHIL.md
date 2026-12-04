# Rapport technique - Rahil Msouhli - Version causale v2

Projet 31 - Master 2 Data Science - avec Zineb. Mise à jour du 1er décembre 2026, branche codex/nettoyage-causal. Données UCI Beijing 2013-2017 historiques et rejouées, 12 stations officielles réelles et 4 capteurs bas coût simulés.

## 1. Périmètre et conservation

La partie Rahil est intégrée au système existant, sans réécriture du Superviseur ni du code des agents. La correction du nettoyage, la régénération des données, des modèles et des expériences ont été explicitement autorisées. La livraison précédente est sauvegardée dans livrables/projet31_rahil_avant_correction_20261201.zip. Les résultats initiaux sont conservés dans resultats/historique/.

## 2. Nettoyage causal et données

420 768 observations, 12 fois 35 064 heures. Les 12 CSV bruts UCI sont conservés et identifiés par SHA256. Le pipeline n’utilise que le passé et les autres stations à t : médiane des six heures strictement précédentes pour les pics isolés, durée de blocage déjà écoulée, rapport spatial sur 30 jours strictement passés, estimation spatiale puis dernière valeur connue. Les températures et points de rosée négatifs sont conservés avec une correction spatiale additive. Une estimation hors plage fixe est rejetée plutôt que bornée à partir du futur.

Les colonnes et leur ordre, le split, le seuil 75 et le code de simulation (graine 42) sont inchangés. pm25_flag signifie désormais : 0 mesuré, 1 spatial, 2 dernière valeur connue. Le vérificateur passe entièrement. Des tests sur données réelles comparent le nettoyage tronqué au nettoyage complet et perturbent le futur : le passé est identique. Les détails et la comparaison appariée de complétion figurent dans le rapport qualité et CORRECTION_NETTOYAGE_CAUSAL.md.

## 3. EDA et variables

Les cinq notebooks exécutés couvrent structure, qualité, distributions, évolution temporelle, stations, cycles horaires/mensuels/saisonniers, pics, corrélations météo, feature engineering, prévision et SHAP. Toutes les interprétations distinguent association prédictive et causalité physique.

Le même module construit PM2.5 courant, retards 1/24/48 h par station, moyenne et écart-type sur 24 h jusqu’à t inclus, heure/jour/mois bruts et cycliques, météo observée à t, direction du vent cyclique, coordonnées, zone et station encodée. pm25_raw, pm25_flag, pm25_24h_mean et peak ne sont jamais des entrées. L’inférence filtre le futur, limite la fenêtre à 72 h et exige les 12 stations et au moins 49 observations par station.

## 4. E2 - Protocole et résultats

Ajustement jusqu’à novembre 2015, sélection décembre 2015-janvier 2016, calibration des intervalles février 2016, test mars 2016-février 2017. Une purge de 48 h empêche les cibles de franchir les frontières. Les mêmes origines sont évaluées pour tous les candidats et horizons. Effectifs : {'fit': 288288, 'selection': 17280, 'calibration': 7776, 'test': 104544}.

Persistance : pm25(t). XGBoost : 450 arbres, profondeur 6, régularisation, graines fixes, modèle par horizon. Prophet : modèle direct par station et horizon, ds=t, y=pm25(t+h), régresseurs disponibles à t, tendance plate et saisonnalités. Aucune météo future. Les modèles sont sélectionnés par MAE de validation, sans réentraînement ultérieur pour garder la calibration indépendante. LSTM facultatif non réalisé.

| Modèle      |   Horizon |   MAE validation |   MAE test |   RMSE test |   R2 test |   Entraînement s |   Inférence test s |
|:------------|----------:|-----------------:|-----------:|------------:|----------:|-----------------:|-------------------:|
| Persistence |        24 |          87.3015 |    57.6535 |     87.57   |   -0.1255 |           0      |             0.0494 |
| Persistence |        48 |         116.288  |    72.9907 |    103.674  |   -0.5804 |           0      |             0.062  |
| XGBoost     |        24 |          75.6437 |    50.6767 |     74.529  |    0.1848 |          18.3669 |             1.8739 |
| XGBoost     |        48 |          91.7905 |    58.4508 |     83.4712 |   -0.0245 |          20.1696 |             1.167  |
| Prophet     |        24 |          75.2251 |    51.6729 |     73.1055 |    0.2156 |          68.7895 |             0.902  |
| Prophet     |        48 |          86.354  |    58.3038 |     81.0136 |    0.035  |          54.1591 |             0.7648 |

+24 h : Prophet retenu, MAE 51.6729, RMSE 73.1055 µg/m³, R² 0.2156. Cibles mesurées seules : n=102173, MAE 51.8865. Historique PM2.5 et cible tous mesurés : n=73806, MAE 50.5348.

Intervalle nominal 90 % : quantile fini des résidus absolus de février, rayon 116.6588 µg/m³, couverture test 90.91%, largeur moyenne 192.94. La dépendance temporelle et la dérive excluent une garantie d’échangeabilité; la couverture est empirique.

+48 h : Prophet retenu, MAE 58.3038, RMSE 81.0136 µg/m³, R² 0.0350. Cibles mesurées seules : n=102165, MAE 58.5271. Historique PM2.5 et cible tous mesurés : n=73552, MAE 57.2651.

Intervalle nominal 90 % : quantile fini des résidus absolus de février, rayon 136.3448 µg/m³, couverture test 93.31%, largeur moyenne 218.16. La dépendance temporelle et la dérive excluent une garantie d’échangeabilité; la couverture est empirique.

## 5. Comparaison avant/après sur mesures communes

Les mêmes cibles réellement mesurées dans les deux versions sont utilisées, sans changer les partitions ou les hyperparamètres. Les intervalles du delta de MAE utilisent 2000 rééchantillonnages de blocs hebdomadaires, graine 42. Les résultats détaillés et la distinction entre coût de complétion et performance de prévision figurent dans le rapport de correction.

+24 h, n=102172 : MAE avant 51.88430, après 51.88371; delta -0.00059 µg/m³; intervalle 95 % [-0.022261491747450905, 0.02197032603889727].

+48 h, n=102164 : MAE avant 58.52136, après 58.52450; delta +0.00314 µg/m³; intervalle 95 % [-0.011424054019178051, 0.018713017891049698].

## 6. E3 - Pics horaires et diagnostic journalier

Le contrat impose peak=int(pm25_pred>75) : concentration horaire. Le rapport qualité utilise la moyenne glissante 24 h >75. E3 sépare la classification horaire et un diagnostic proxy confrontant cette décision horaire à la classe journalière réelle. Ce proxy ne constitue pas un modèle de moyenne journalière. Le niveau de ville est déterminé par la médiane à +24 h dans les règles inchangées.

+24 h : précision 0.5145, rappel 0.7164, F1 0.5989; FP 26056, FN 10932. Matrice [[TN,FP],[FN,TP]] : [[39946, 26056], [10932, 27610]].

+48 h : précision 0.4306, rappel 0.6857, F1 0.5290; FP 34696, FN 12027. Matrice [[TN,FP],[FN,TP]] : [[31586, 34696], [12027, 26235]].

## 7. Explicabilité SHAP

XGBoost est expliqué par TreeExplainer sur 600 cas test; Prophet retenu est expliqué aux deux horizons par sa décomposition linéaire exacte en régresseurs standardisés et bases de Fourier. LinearExplainer utilise 100 cas du fit par station et 50 cas test par station, soit 600 par horizon. La reconstruction de la prévision est vérifiée à 1e-6. Summary, Bar et Waterfall faible/typique/élevé sont fournis. Les valeurs à gauche des Waterfall Prophet sont standardisées; les contributions sont en µg/m³.

Les explications portent sur la sortie avant borne [0,1000]. Les variables sont corrélées; le fond et l’hypothèse interventionnelle influencent les contributions. Les bases et coefficients sont spécifiques aux stations. Importance prédictive ne signifie pas causalité.

## 8. Agents, LLM et dashboard

Le code des agents et du Superviseur est inchangé. Le Prévisionniste charge les nouveaux modèles, transformations, métadonnées et quantiles, et produit 24 lignes conformes. Le Recommandeur utilise resume_previsions, un JSON LLM Ollama local et un secours déterministe explicitement identifié. Il transmet les rejets du Critique, incrémente les versions et conserve l’injection de démonstration. Groq reste bloqué sans opt-in de dépenses; aucun appel payant n’a été réalisé.

Le dashboard existant conserve les scénarios, carte, capteurs, journal, graphe et validation humaine. Il affiche horizons/stations, historique, intervalles, comparaison des modèles, E2/E3/E4, SHAP et résultats actuels/historiques clairement distingués. Seuls les conseils effectivement validés sont affichés comme publiés. La validation manuelle est active par défaut; les simulations d’approbation des tests et les accords automatiques de E5 sont explicitement signalés.

## 9. Calibration, E4 et E5

Le script original de calibration a été exécuté sur les données causales. models/calibrateur_provenance.json lie par SHA256 le modèle, les données et le script, et décrit le filtre split=train ainsi que les dates de validation/réentraînement. Les observations de test ne sont pas utilisées pour l’ajustement. Les résultats E1 et E5 initiaux restent archivés.

E4 substitue hors ligne la série PM2.5 de quatre stations par les mesures brutes ou calibrées des capteurs simulés. Les variables PM2.5 sont recalculées; météo et cibles restent officielles. Les pertes courtes sont reportées au plus 3 h; les autres origines sont retirées conjointement. Le transfert de distribution est une limite. L’interface fenetre_ref reste inchangée; une extension en ligne exige une validation commune.

| Source   |   Horizon |     n |     MAE |    RMSE |     R2 |
|:---------|----------:|------:|--------:|--------:|-------:|
| brut     |        24 | 34659 | 56.3182 | 78.656  | 0.1018 |
| brut     |        48 | 34659 | 59.8832 | 82.4423 | 0.0117 |
| calibre  |        24 | 34659 | 52.5741 | 73.5758 | 0.2141 |
| calibre  |        48 | 34659 | 59.1542 | 81.7634 | 0.0279 |

E5 : 2016-03-01 au 2017-02-28 18:00, pas de 6 h : année de test complète. Agents de Rahil sur données causales v2; secours déterministe pour isoler les boucles. Les conseils sont déterministes pour isoler le contrôle des boucles; le LLM réel est testé séparément.

| Configuration   |   cycles |   conseils_faux_publies |   redactions_par_cycle |
|:----------------|---------:|------------------------:|-----------------------:|
| sans_boucles    |     1460 |                     275 |                   1    |
| avec_boucles    |     1460 |                       0 |                   1.19 |

## 10. Validation et limites restantes

Suite globale exécutée : 36 tests, 0 échec, 0 erreur, 0 ignoré. Résultats machine : resultats/tests_rahil.xml.

Les tests contrôlent la causalité du nettoyage, les valeurs météo négatives, les divisions par zéro, les valeurs initiales inconnues, la détection de blocage après durée écoulée, la parité de l’évaluateur exact Prophet avec Prophet.predict, les interfaces, les partitions, les prévisions et le dashboard. Les tests JSON utilisent de faux serveurs; le journal llm_reel_rahil.json prouve séparément une génération réelle avec rejet et correction.

Les journaux .audit/correction_20261201/ et resultats/tests_rahil.xml constituent les preuves d’exécution. Les empreintes de tous les fichiers protégés sont vérifiées. Les avertissements de dépréciation de bibliothèques ne sont pas assimilés à des échecs.

Limites : capteurs simulés; complétion imparfaite; disponibilité météo à t supposée sans délais; un seul découpage train/test historique; intervalles larges dépendants de février; erreurs lors des pics; LSTM facultatif non réalisé; petit LLM local sans validation linguistique exhaustive; E4 en ligne non appliquée. Les durées de E5 mesurées sous charge concurrente sont indicatives et ne constituent pas un benchmark de latence.

## Références

UCI Beijing : https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data
Prophet : https://facebook.github.io/prophet/docs/seasonality%2C_holiday_effects%2C_and_regressors.html
SHAP LinearExplainer : https://shap.readthedocs.io/en/stable/generated/shap.LinearExplainer.html
Validation chronologique : https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
