# AirSentinel — conformité et adaptations

La fiche de projet est une référence de périmètre, pas une preuve que chaque
exigence a été satisfaite par les données effectivement disponibles.

| Exigence | Version livrée | Limite restante |
|---|---|---|
| Six rôles agentiques | Implémentés, contrôles et renvois tracés | — |
| Nettoyage causal | Audits de préfixe et perturbation future | Disponibilité contemporaine supposée dans UCI |
| Prévision +24/+48 | Trois familles, validation purgée, SHAP | Précision limitée à +48 h |
| E1 avec EPA | Ajoutée comme référence fixe | Instrument cf_1 non vérifié : transfert exploratoire |
| E3 au seuil 15 | Modèles dédiés à la moyenne 24 h | Prévalence forte ; référence toujours dépassement fournie |
| E4 MAE/F1 | Origines appariées, brut/calibré, fusion intégrée en option | Vérité de la station voisine, capteurs simulés |
| E5 | Année complète, deux bras | Erreurs injectées et approbations simulées |
| LLM de recommandation et de relecture | Ollama réellement testé | Pas d’étude statistique complète des erreurs linguistiques |
| Mémoire SQLite | États, décisions, calibrateur et reprise humaine | Pause applicative, pas checkpoint natif LangGraph |
| Collecte Open-Meteo | Requête réelle exécutée | Météo de modèle, pas observation instrumentale |
| Collecte OpenAQ | Client v3 et tests contrôlés | Clé personnelle absente, collecte authentifiée non validée |
| ≥ 5 capteurs bas coût | Cinq séries explicitement simulées | Ne prouve pas un réseau physique commun de six mois |
| Casablanca / ville choisie | Pékin, douze stations UCI | Adaptation territoriale à faire accepter |
| Format UTC | Exports UTC et sample.csv fournis | Contrat historique interne UTC+8 conservé |
| Python 3.11 | Environnement figé testé sous 3.13.5 | Compatibilité 3.11 non revendiquée |
| Rapport, interface, vidéo, présentation | Livrables préparés et contrôlés | Répétition et appropriation par les deux étudiantes |

Les derniers points externes ne peuvent pas être déclarés résolus par du code :
la clé OpenAQ doit être configurée et la couverture réelle vérifiée. L’encadrant
doit accepter l’usage des données UCI et des capteurs simulés, ou demander un
nouveau protocole fondé sur un réseau réel. Aucun remplacement silencieux n’est fait.
