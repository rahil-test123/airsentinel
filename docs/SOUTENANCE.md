# AirSentinel — préparation de soutenance

Tous les chiffres ci-dessous viennent des fichiers `resultats/*.json` de la version finale
(simulation v3, modèles v3). Le rapport `output/pdf/Rapport_Final_AirSentinel.pdf` est
généré à partir des mêmes fichiers.

## Répartition proposée, 12 à 15 minutes

Zineb présente le problème, les données et la calibration (diapositives 1–5).
Rahil présente les partitions, les modèles, SHAP, E3 et E4 (6–10).
Zineb explique l’ablation E5 et la mémoire (11–12).
Rahil réalise la démonstration et présente les limites (13–14).
Les deux répondent aux questions ; les références sont en dernière diapositive.

## Chiffres clés

| Expérience | Résultat |
|---|---|
| E1 calibration (5 capteurs, test) | MAE 41,77 sans correction → 8,08 µg/m³ (régression polynomiale, choisie en validation) |
| E1 capteur jamais vu | MAE moyenne 12,7 µg/m³ (polynomiale) et 12,3 (XGBoost), modèle appris sur les 4 autres capteurs |
| E1 pannes | Encrassement : 96,6 % des heures signalées, en 17 h ; valeur bloquée : 76,4 %, en 11 h ; fausses alertes 0,24 % |
| E2, résultat vérifiable (sans météo prévue) | MAE 50,12 (+24 h, R² 0,22) et 57,33 (+48 h, R² 0,04) ; persistance 57,65 et 72,99 |
| E2, expérience simulée (météo prévue = observations futures bruitées) | MAE 32,42 (+24 h) et 37,66 (+48 h) — à confirmer avec de vraies prévisions |
| Intervalles 90 % | Couverture test 89,8 % (+24 h) et 91,3 % (+48 h) |
| E3 horaire (75), météo simulée | MCC 0,63 (+24 h) et 0,55 (+48 h) ; ROC-AUC 0,91 et 0,87 |
| E3 moyenne 24 h (15), météo simulée | MCC 0,56 (+24 h) et 0,32 (+48 h) ; « toujours dépassement » : MCC 0 |
| E4 (+24 h, horaire) | Stations 32,40 · capteurs bruts 34,78 · capteurs calibrés 32,63 |
| E5 (1 460 cycles) | Conseils faux publiés 275 → 0 ; mesures très fausses 226 → 38 ; MAE capteurs 10,51 → 7,49 |

## Questions à préparer ensemble

- **Pourquoi Pékin ?** Historique long et multistation disponible. Ne pas prétendre
  que le modèle est validé pour Casablanca.
- **Les capteurs sont-ils réels ?** Les douze stations le sont ; les cinq capteurs
  bas coût et leurs pannes sont simulés.
- **La calibration n’est-elle pas circulaire ?** Non. Le simulateur v3 utilise une forme
  d’erreur que le Calibrateur ne connaît pas (seuil d’humidité à 35 %, réponse
  sous-linéaire, effet de la température, paramètres propres à chaque capteur). On teste
  aussi un capteur jamais vu, avec un modèle appris sur les quatre autres.
- **D’où viennent les seuils du Calibrateur ?** Ils sont appris sur la validation :
  erreur tolérée = 2 × 99e percentile de l’erreur médiane sur 48 h ; bande normale du
  biais = percentiles 2,5–97,5. Seule la bande de panne (0,67 ; 1,5) est fixée.
- **Que se passe-t-il si la station voisine manque ?** Le Calibrateur prend la station
  officielle la plus proche dans un rayon de 15 km. Avec moins de trois capteurs, il le
  signale et ne compare qu’à la référence.
- **Quelle est la vraie performance de la prévision ?** Avec les seules informations
  disponibles à t : MAE 50,12 à +24 h et 57,33 à +48 h (meilleur que la persistance, mais
  peu précis à +48 h). Le score de 32,42 / 37,66 vient d’une **expérience simulée** : il
  montre ce qu’apporterait une vraie prévision météo, il n’est pas mesuré sur de vraies
  prévisions. Toujours présenter les deux chiffres ensemble.
- **La météo prévue n’est-elle pas une triche ?** Ce n’est pas une donnée réelle : ce sont
  les observations futures plus une erreur réaliste (2 °C sur la température à +24 h, erreur régionale persistante).
  Le modèle ne voit jamais la météo réelle. Test de robustesse : avec une erreur doublée,
  la MAE passe à 36,6 (+24 h) et 45,3 (+48 h), toujours meilleure que sans météo prévue.
  Limite à dire : la qualité réelle d’Open-Meteo sur Pékin en 2016 n’est pas connue.
- **Et si Open-Meteo est indisponible ?** Le Prévisionniste passe au modèle de secours
  sans météo prévue, avec ses propres intervalles, et l’écrit dans le journal.
- **Comment le modèle est-il choisi ?** Moyenne de la MAE sur cinq saisons (hiver 2014-15
  à hiver 2015-16), puis ré-entraînement final avant mars 2016. Le test (mars 2016 –
  février 2017) n’est évalué qu’une fois.
- **Pourquoi deux seuils ?** Le contrat horaire conserve 75 ; le seuil de 15 de la fiche
  est évalué avec une cible moyenne sur 24 h et des modèles dédiés.
- **Le F1 de 0,95 est-il excellent ?** Pas seul : 88,5 % des moyennes dépassent 15, et une
  règle « toujours dépassement » obtient déjà 0,94. On regarde le MCC : 0,56 à +24 h
  contre 0 pour la règle triviale.
- **La calibration sert-elle à la prévision ?** Oui (E4) : avec les capteurs bruts, la MAE
  augmente ; avec les capteurs calibrés, elle revient presque au niveau des stations.
- **Qu’apportent les agents ?** E5 : les 275 conseils faux injectés ne sont jamais publiés,
  les mesures capteurs très fausses passent de 226 à 38. Ce n’est pas une preuve
  universelle de fiabilité du LLM.
- **Où est la mémoire ?** SQLite conserve cycles, décisions et états des capteurs.
  La validation humaine utilise la pause native de LangGraph (`interrupt`, `SqliteSaver`) :
  après redémarrage, le graphe reprend au même nœud avec `Command(resume=…)`.
- **L’humain a-t-il réellement approuvé E5 ?** Non, les réponses y sont simulées.
  La validation explicite et la reprise sont testées séparément.
- **Python 3.11 ?** La suite de tests passe sous 3.11 (avec `requirements.txt`) et 3.13.5.
- **Pourquoi le nettoyage a-t-il été corrigé ?** Les fenêtres centrées et le remplissage
  arrière consultaient le futur. Les audits montrent maintenant qu’une modification future
  ne change pas le passé.

## Avant la remise

Relire le rapport ensemble, choisir un profil SQLite indépendant pour la démo, vérifier
Ollama, tester la carte en mode « Plan hors ligne », et répéter sans modifier les modèles.
Faire confirmer les adaptations de la fiche : données UCI, réseau simulé et ville.
