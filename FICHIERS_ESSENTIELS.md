# AirSentinel — fichiers essentiels

Ce qu’il faut connaître pour lancer, présenter et défendre le projet.
Tout le reste est soit généré, soit archivé (`archives/`, `resultats/historique/`).

## Lancer

| Fichier | Rôle |
|---|---|
| `README.md` | Installation (Python 3.11 ou 3.13), commandes, limites |
| `requirements.txt` / `requirements-lock.txt` | Dépendances (lock exact : Python ≥ 3.12) |
| `.env.example` | Modèle des variables (clé OpenAQ, Ollama) — copier en `.env`, jamais sur GitHub |
| `app.py` | Interface Streamlit de démonstration |
| `lancer_systeme.py` | Un cycle en terminal, reprise d’un conseil en attente |
| `demo_agents.py` | Les situations du Collecteur et du Calibrateur |

## Code des agents

| Fichier | Rôle |
|---|---|
| `superviseur.py` | Graphe LangGraph, renvois, pause native pour la validation humaine |
| `agents/collecteur.py` | Fenêtre de données, re-collecte, signalement |
| `agents/calibrateur.py` | Calibration, seuils appris, exclusion / recalibration / réintégration, repli |
| `agents/previsionniste.py` | Prévision +24/+48 h avec météo prévue, secours sans météo |
| `agents/recommandeur.py` | Conseil rédigé par Ollama (secours déterministe identifié) |
| `agents/critique.py` | Vérification de la prévision et du conseil |
| `projet31/` | Système complet : mémoire SQLite, fusion des capteurs, contrats UTC, collecte API |
| `forecasting/` | Variables, météo prévue, protocole des 5 saisons, modèles, SHAP |

## Données et modèles

| Fichier | Rôle |
|---|---|
| `data/reference_clean.csv` | 12 stations, nettoyage causal v2 |
| `data/low_cost_raw.csv`, `data/complet/` | Capteurs simulés (v3), 4 + 1 |
| `data/meteo_prevue.parquet` | Prévisions météo simulées pour le rejeu historique |
| `models/` | Calibrateur, Prévisionniste (+ secours), modèles journaliers |

## Reproduire (dans cet ordre)

1. `nettoyage_donnees.py`
2. `python -m forecasting.meteo_prevue`
3. `entrainer_calibrateur.py` (E1, 4 capteurs)
4. `entrainer_previsionniste.py` (E2, E3 horaire)
5. `scripts/completer_experiences.py` (E1 5 capteurs, E3 journalier, E4)
6. `scripts/experience_e5_complete.py` (E5)
7. `scripts/rapport_final.py` (rapport PDF)
8. `python -m pytest -q`

## Résultats et livrables

| Fichier | Contenu |
|---|---|
| `resultats/E1_calibration.json`, `E1_complet.json` | Calibration, pannes, capteur jamais vu |
| `resultats/E2_prevision.json` | Quatre modèles, 5 saisons, intervalles, robustesse météo, secours |
| `resultats/E3_detection_pics.json`, `E3_seuil15_journalier.json` | Détection (MCC, exactitude équilibrée, ROC-AUC) |
| `resultats/E4_complet.json` | Stations / capteurs bruts / calibrés |
| `resultats/E5_complet.json` | Effet des boucles sur une année |
| `resultats/tests_finaux.xml`, `tests_python311.xml` | Tests sous Python 3.13 et 3.11 |
| `output/pdf/Rapport_Final_AirSentinel.pdf` | Rapport de 30 pages (source : `docs/RAPPORT_FINAL_AIRSENTINEL.md`) |
| `output/video/AirSentinel_demo_3min.mp4` | Démonstration de secours (version finale) |
| `docs/SOUTENANCE.md` | Chiffres clés et réponses aux questions |
| `docs/DEMONSTRATION.md` | Déroulé de la démonstration |
| `docs/CONFORMITE.md` | Exigences de la fiche et adaptations |
