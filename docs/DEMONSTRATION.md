# AirSentinel — démonstration de trois minutes

La vidéo de secours filme le vrai tableau de bord local. Les légendes ajoutées
expliquent les étapes ; les observations et les décisions ne sont pas inventées.

| Temps | Écran | À expliquer |
|---|---|---|
| 0–12 s | Accueil et réseau | Pékin 2013–2017, douze stations, cinq capteurs simulés |
| 12–35 s | Cycle | Contrôle des données, prévision, conseil et vérification |
| 35–55 s | Prévisions | Deux horizons, météo prévue, intervalles par niveau |
| 55–80 s | Erreur volontaire et décisions | Le Critique rejette puis le Recommandeur réécrit |
| 80–95 s | Graphe | Parcours réel et retour vers l’auteur |
| 95–115 s | Calibration | E1 (simulation indépendante, capteur jamais vu), détection des pannes |
| 115–135 s | Évaluation | E2 quatre modèles, MCC au seuil 15, E4 stations/brut/calibré |
| 135–178 s | Risque élevé et validation | Pause LangGraph, puis décision explicite |
| 178–180 s | Conclusion | Résultats reproductibles et limites visibles |

Pour démontrer une attente certaine, utiliser le scénario « Risque très élevé
(28/01/2017) », un épisode réel du jeu de données, plutôt que de forcer un niveau.
La preuve LLM réelle se produit avec Ollama lancé : `python scripts/verifier_systeme_complet.py`.
La reprise après redémarrage est prouvée séparément par deux instances du système.

Sans Internet le jour de la soutenance : dans la barre latérale, choisir
« Fond de carte : Plan hors ligne ». Tout le reste fonctionne sans connexion
(Ollama local ou secours déterministe identifié).

**Vidéo de secours.** La vidéo `output/video/AirSentinel_demo_3min.mp4` a été
enregistrée avant la version finale : les tableaux E1–E5 qu’elle montre ont des
anciens chiffres. La réenregistrer avec `scripts/enregistrer_demo.cjs` (ou une
capture d’écran) avant de la montrer.

Phrase de correction : « Nous avons supprimé les informations futures du nettoyage
et réévalué les modèles avec un protocole chronologique. »

La vidéo est sans voix ; elle comporte des légendes. Les étudiantes peuvent
enregistrer leur propre commentaire pendant la répétition.
