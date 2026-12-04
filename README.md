# AirSentinel

Surveillance et prévision de la qualité de l’air par un système multi-agents.
Projet 31, Master DSBD/IA. Contributions de Rahil Msouhli et Zineb.

## Lancer en trois commandes sous Windows

Depuis la racine du dépôt, avec Python **3.13.5** (environnement figé). La suite de tests
passe aussi sous **Python 3.11** avec `requirements.txt` (le fichier lock exige Python ≥ 3.12) :

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-lock.txt
.\.venv\Scripts\python -m streamlit run app.py
```

Les données historiques nettoyées et les modèles de démonstration sont fournis.
Le mode initial rejoue les observations de Pékin de 2013 à 2017. Douze stations
officielles réelles et **cinq capteurs bas coût simulés** sont distingués.
Les sources et les résultats actuels ne sont pas confondus avec ce rejeu.

## Ce qui fonctionne

- Collecteur et contrôle de qualité, calibration (cinq méthodes), seuils appris sur la validation,
  exclusion, recalibration, réintégration et repli sur la station officielle la plus proche.
- Prévisions horaires +24/+48 : persistance, XGBoost, Prophet et XGBoost avec météo prévue,
  sélection sur cinq saisons, intervalles à 90 % par niveau prévu, SHAP.
- Modèle de secours sans météo prévue si la prévision météo manque à l’heure du cycle.
- Recommandeur Ollama, Critique déterministe et relecture locale supplémentaire.
- Graphe LangGraph, renvois bornés, refus de publication et repli explicite.
- SQLite : cycles, journal, mémoire des agents ; validation humaine par la pause native
  LangGraph (`interrupt`, `SqliteSaver`), reprise après redémarrage.
- Carte avec fond OpenStreetMap ou plan hors ligne (choix dans la barre latérale).
- E1–E5, dont EPA exploratoire, modèles dédiés à la moyenne 24 h au seuil de 15 et E4 avec F1.
- Exports UTC de la fiche, sans modifier le contrat historique ni le seuil horaire 75.
- Collecteurs OpenAQ v3 et météo Open-Meteo ; mode de visualisation des données actuelles.

La source des prévisions se choisit dans « Tests de robustesse » : stations
officielles, ou capteurs calibrés avec repli officiel. Ce dernier mode est un
**transfert expérimental** vers les stations voisines. Les scores E2 décrivent le
mode officiel ; E4 décrit séparément le transfert.

## Validation OpenAQ

Pour valider une collecte OpenAQ authentifiée (partie 6), voir
`docs/VALIDATION_OPENAQ.txt`. La commande `python scripts/configurer_openaq.py`
ouvre une saisie locale masquée de la clé ; `python scripts/valider_openaq.py`
teste Casablanca et conserve un bilan, puis `--ville pekin` teste Pékin.
Le périmètre expérimental retenu par l'équipe se trouve dans `docs/PERIMETRE_PROJET.txt`.

## Organisation du code

- `agents/` : collecte, calibration, prévision, recommandation et contrôle.
- `forecasting/` : variables, protocole d'évaluation, modèles et stockage portable.
- `projet31/` : intégration du système, mémoire SQLite et connecteurs externes.
- `outputs/forecasting/` : prédictions, erreurs et sorties des expériences.
- `scripts/` : entraînement complémentaire, validation et préparation des livraisons.
- `tests/` : vérifications du nettoyage, des modèles, des agents et de l'interface.

## LLM local

Installer Ollama puis exécuter `ollama pull qwen2.5:1.5b` et démarrer son service.
Le système utilise un secours déterministe clairement identifié si le service est
absent. Aucun service payant n’est activé par défaut. Copier `.env.example` en
`.env` seulement si ce dernier n’existe pas déjà. Ne jamais versionner les clés.

```powershell
.\.venv\Scripts\python lancer_systeme.py --critique-llm --erreur-conseil
.\.venv\Scripts\python lancer_systeme.py --source calibre --profil demonstration
```

Les risques très élevés restent en attente. La commande affiche l’identifiant du
cycle pour reprendre avec `--reprendre ID --decision valider` ou `refuser`, sous
le même `--profil`. La validation automatique de l’ancien `main.py` est réservée
aux expériences historiques ; utiliser `lancer_systeme.py` pour la reprise persistante.

## Données actuelles et limite d’activation

La requête météo a été testée réellement. Open-Meteo fournit des **sorties de
modèles**, pas les mesures instrumentales de vos stations.

Pour OpenAQ, créer un compte sur <https://explore.openaq.org/register>, puis placer
sa clé dans `OPENAQ_API_KEY` dans `.env`. Le contrôle authentifié du 4 décembre 2026
a téléchargé 190 mesures horaires réelles sur trois capteurs de Pékin. Les échantillons
sont historiques (2021, 2023, 2025). Aucun capteur PM2.5 n'a été retourné dans le rayon
de 25 km testé à Casablanca. Les preuves sont dans `data/actuelles/validation/`.
Les preuves de cette vérification sont aussi conservées dans `resultats/collecte_openaq/`.
Ce contrôle ne prouve pas cinq capteurs bas coût physiques ni six mois communs.

```powershell
.\.venv\Scripts\python collecter_donnees.py --meteo
.\.venv\Scripts\python collecter_donnees.py --stations
.\.venv\Scripts\python collecter_donnees.py --capteur IDENTIFIANT_PM25
```

Les observations sont dédupliquées en SQLite, horodatées en UTC et vérifiées en
µg/m³. Le mode actuel n’active pas les modèles historiques : il faut contrôler les
stations, les dates de disponibilité, la météo, la couverture et la validité récente
du modèle. Le périmètre retenu est un prototype historique avec cinq séries de
capteurs simulées, décrit dans `docs/PERIMETRE_PROJET.txt`.

## Reproduire et vérifier

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python verifier_donnees.py --donnees data
.\.venv\Scripts\python scripts\completer_experiences.py
.\.venv\Scripts\python scripts\experience_e5_complete.py
.\.venv\Scripts\python scripts\verifier_systeme_complet.py
```

La dernière commande exige Ollama réellement disponible. E5 utilise explicitement
des conseils déterministes et des validations humaines simulées afin d’isoler les
boucles. Ce protocole n’est pas un test statistique des erreurs spontanées du LLM.

Les données brutes UCI peuvent être récupérées par `scripts/telecharger_uci.py`.
La régénération complète s’effectue dans cet ordre : `nettoyage_donnees.py`,
`python -m forecasting.meteo_prevue`, `entrainer_calibrateur.py`, `entrainer_previsionniste.py`,
`scripts/completer_experiences.py`, `scripts/experience_e5_complete.py`, puis
`scripts/rapport_final.py`. Les résultats des versions précédentes sont dans
`resultats/historique` ; la liste des fichiers utiles est dans `FICHIERS_ESSENTIELS.md`.

**Météo prévue (expérience simulée).** Sans information future, la meilleure MAE est
50,12 µg/m³ à +24 h et 57,33 à +48 h. Les scores 32,42 / 37,66 viennent d’une expérience :
aucune archive de prévisions météo n’existe pour Pékin 2013–2017.
Pour le rejeu historique, les prévisions sont simulées à partir des observations
futures auxquelles on ajoute une erreur réaliste (`forecasting/meteo_prevue.py`). Le modèle ne
voit jamais la météo réelle future ; en fonctionnement réel, la source serait Open-Meteo.

## Livrables

- `output/pdf/Rapport_Final_AirSentinel.pdf` : rapport commun et limites.
- `docs/RAPPORT_FINAL_AIRSENTINEL.md` : source éditable du rapport.
- `docs/SOUTENANCE.md` : déroulé et questions de préparation.
- `docs/DEMONSTRATION.md` : scénario de trois minutes.
- `output/video/AirSentinel_demo_3min.mp4` : démonstration de secours, sans voix et légendée.
- `resultats/tests_windows.xml` : 65 tests réussis sous Windows / Python 3.13.5 le 4 décembre 2026.
- `resultats/tests_finaux.xml` et `tests_python311.xml` : reçus de 61 tests de l'archive transmise avant l'ajout des quatre contrôles OpenAQ.
- `resultats/validation_systeme_complet.json` : Recommandeur et Critique Ollama réels, reprise humaine réelle, produits sur Windows et associés aux empreintes actuelles des modèles.
- `resultats/E1_complet.json`, `E3_seuil15_journalier.json`, `E4_complet.json`, `E5_complet.json`.
- `docs/CONFORMITE.md` : état du plan de travail de l'équipe et limites expérimentales.

La présentation modifiable est conservée dans Spaces ; son lien figure dans
`docs/SOUTENANCE.md`. La vidéo MP4 est fournie dans l’archive de livraison.
Attention : la présentation Spaces a été inspectée le 4 décembre et contient encore
les résultats v2 de Prophet (R² 0,216 / 0,035). Ses chiffres restent à actualiser
avant la soutenance à partir de `docs/CHIFFRES_ANCIENS_NOUVEAUX.md`.

## Sources

UCI Beijing Multi-Site Air Quality, DOI 10.24432/C5RK5G, CC BY 4.0 :
<https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data>.
Calibration EPA de référence : Barkjohn et al. (2021),
<https://amt.copernicus.org/articles/14/4617/2021/> ; formule PurpleAir cf_1 appliquée
ici hors domaine instrumental vérifié, à titre exploratoire.
API : <https://docs.openaq.org/> et <https://open-meteo.com/en/docs>.

## Si les modèles ne se chargent pas (Windows ou autre)

Les modèles XGBoost sont stockés au format JSON officiel de XGBoost et leurs empreintes sont
contrôlées (`models/EMPREINTES.json`). Deux causes possibles, toujours signalées clairement :

1. **XGBoost trop ancien** (moins de 3.2) : les anciennes versions lisent mal nos modèles et
   donneraient des prévisions fausses ; le système refuse donc de démarrer.
   Corriger avec `python -m pip install -r requirements.txt`, puis vérifier
   `python -c "import xgboost; print(xgboost.__version__)"`.
2. **Fichier abîmé** pendant la copie ou la décompression : ré-extraire le ZIP, ou
   reconstruire les modèles avec `python scripts/reconstruire_modeles.py` (40 à 60 min).

Pour produire la preuve LLM réelle de cette version (Ollama lancé) :
`python scripts/verifier_systeme_complet.py`, puis `python scripts/rapport_final.py`.
Pour tester la collecte OpenAQ : mettre `OPENAQ_API_KEY` dans `.env`, puis
`python collecter_donnees.py --stations`.
