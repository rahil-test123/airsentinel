# AirSentinel — conformité et adaptations

La fiche a été rédigée par l'équipe pour organiser son travail. Elle ne constitue
pas un cahier des charges imposé par l'encadrant. Le périmètre retenu est un
prototype expérimental historique avec cinq séries de capteurs bas coût simulées.

| Exigence | Version livrée | Limite restante |
|---|---|---|
| Six rôles agentiques | Implémentés, contrôles et renvois tracés | — |
| Seuils du Calibrateur | Appris sur la validation (erreur tolérée, bande normale du biais) ; repli sur la station la plus proche | Bande de panne fixe et documentée |
| Nettoyage causal | Audits de préfixe et perturbation future | Disponibilité contemporaine supposée dans UCI |
| Prévision +24/+48 | Quatre modèles, sélection sur cinq saisons, météo prévue, SHAP, secours sans météo | Météo prévue simulée en rejeu historique |
| E1 avec EPA | Cinq méthodes + EPA, simulation indépendante, test sur capteur jamais vu | EPA : instrument cf_1 non vérifié, transfert exploratoire |
| E3 au seuil 15 | Modèles dédiés à la moyenne 24 h ; MCC, exactitude équilibrée, ROC-AUC | Prévalence forte : le F1 seul n’est pas interprété |
| E4 MAE/F1 | Origines appariées, stations / brut / calibré | Vérité de la station voisine, capteurs simulés |
| E5 | Année complète, deux bras | Erreurs injectées et approbations simulées |
| LLM de recommandation et de relecture | Ollama réellement testé | Pas d’étude statistique complète des erreurs linguistiques |
| Mémoire SQLite | États, décisions, mémoire des agents ; pause native LangGraph (interrupt + SqliteSaver) | — |
| Collecte Open-Meteo | Requête réelle exécutée | Météo de modèle, pas observation instrumentale |
| Collecte OpenAQ | Authentification réelle et 190 mesures horaires historiques sur trois capteurs de Pékin ; dates de requête corrigées pour l'API v3 | Échantillons anciens ; pas de prévision actuelle ni de réseau réel de six mois validé |
| ≥ 5 capteurs bas coût | Cinq séries explicitement simulées | Ne prouve pas un réseau physique commun de six mois |
| Casablanca / ville choisie | Pékin, douze stations UCI | Les conclusions historiques sur Pékin ne décrivent pas Casablanca |
| Format UTC | Exports UTC et sample.csv fournis | Contrat historique interne UTC+8 conservé |
| Python 3.11 | Suite de tests exécutée sous 3.11 (requirements.txt) et 3.13.5 (lock) | Le lock exact exige Python ≥ 3.12 |
| Rapport, interface, vidéo, présentation | Rapport et interface régénérés ; carte hors ligne | La présentation Spaces liée au README conserve les chiffres v2 ; mise à jour restante |

Le réseau physique commun de six mois n'est pas revendiqué par ce prototype.
La calibration porte sur des défauts simulés, l'évaluation sur les observations
historiques et la connexion OpenAQ sur les échantillons effectivement reçus.
Aucun accord externe ni achat de capteurs n'est requis par le plan de travail
interne. Voir `PERIMETRE_PROJET.txt` et `VALIDATION_OPENAQ.txt` pour le protocole
retenu et les limites de la vérification.
