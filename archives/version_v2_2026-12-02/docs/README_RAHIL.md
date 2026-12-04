# Projet 31 - Prévision et recommandations de Rahil

Intégration dans le système existant de Zineb, branche `codex/nettoyage-causal` (version antérieure : `feature/rahil-forecasting`).
Les archives d'origine sont conservées dans `tmp/archives/`, les contrôles initiaux
dans `.audit/`. Aucun push n'est effectué.

## Démarrer sous Windows PowerShell

L'interface du 2 décembre 2026 adopte une présentation sobre : typographie
hiérarchisée, carte claire, indicateurs compacts et réglages de robustesse regroupés.
L'accueil présente le réseau, les performances historiques et les paramètres du
cycle, avec un lancement direct et un retour à l'accueil. Les sept
onglets scientifiques restent accessibles après exécution d'un cycle. Les
prévisions, modèles et agents ne sont pas modifiés par cette évolution visuelle.

Depuis le dossier du projet :

```powershell
.\.venv\Scripts\python -m streamlit run app.py
# Autre terminal :
.\.venv\Scripts\python main.py --heure "2016-04-10 12:00"
.\.venv\Scripts\python main.py --heure "2016-04-10 12:00" --erreur-conseil
.\.venv\Scripts\python main.py --heure "2016-12-20 12:00"
```

Les modèles fournis sont déjà entraînés. Les données sont historiques, rejouées
en heure locale de Pékin (UTC+8). Ce n'est pas une collecte actuelle. Douze
stations officielles réelles et quatre capteurs bas coût simulés restent distingués.
Les scénarios avant mars 2016 servent aux démonstrations de fonctionnement et ne
constituent pas une évaluation hors apprentissage.
L'environnement testé utilise Python 3.13.5; les versions exactes des dépendances
sont figées dans `requirements-lock.txt`.

## Installation reproductible

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-lock.txt
.\.venv\Scripts\python -m ipykernel install --user --name projet31-rahil --display-name "Projet31 Rahil (.venv)"
Copy-Item .env.example .env
```

Ne pas remplacer un `.env` contenant déjà votre configuration. Aucun secret ne
figure dans le code. `.env`, `.venv`, les outils locaux et les fichiers temporaires
sont exclus de Git et de l'archive de livraison.

## Recommandeur LLM local

Ollama est installé localement dans `.tools/ollama` sur cet environnement. Le
modèle de démonstration est `qwen2.5:1.5b`. Si le service n'est pas lancé :

```powershell
& '.\.tools\ollama\ollama.exe' serve
# Autre terminal, uniquement si le modèle n'est pas encore présent :
& '.\.tools\ollama\ollama.exe' pull qwen2.5:1.5b
```

Sur une autre machine, installer Ollama depuis son site officiel. Le paquet de
livraison n'inclut ni son exécutable ni ses poids. Le Recommandeur appelle l'API
locale, exige un JSON contenant deux textes et transmet au LLM les raisons de
rejet du Critique. L'auteur et le journal identifient **LLM Ollama** ou **secours
déterministe**. Un essai échoué n'est jamais présenté comme une génération LLM.
Les tests unitaires avec faux serveur vérifient le protocole; le scénario
`llm_local_reel` de `resultats/integration_rahil.json` retrace le test réel.

Groq est pris en charge mais bloqué par défaut. Pour l'utiliser, renseigner
`GROQ_API_KEY`, `GROQ_MODEL`, `RAHIL_LLM_PROVIDER=groq` et, seulement après accord
sur les dépenses, `RAHIL_ALLOW_PAID_API=true`. Aucun appel API payant n'est
nécessaire pour utiliser ou reproduire les résultats scientifiques.

## Reproduire les expériences

```powershell
.\.venv\Scripts\python entrainer_previsionniste.py
.\.venv\Scripts\python preparer_E4.py
.\.venv\Scripts\python scripts\notebooks_rahil.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python scripts\verifier_integration.py
.\.venv\Scripts\python scripts\verifier_llm_reel.py
# E5 annuelle, plus longue et dans des fichiers distincts :
.\.venv\Scripts\python scripts\verifier_integration.py --e5-full
```

La correction causale du 1er décembre 2026 autorise la régénération des données,
de la calibration et de E5. Les résultats initiaux restent archivés dans
`resultats/historique/` et dans `livrables/projet31_rahil_avant_correction_20261201.zip`.
Pour refaire le pipeline complet après extraction des 12 CSV UCI :

```powershell
.\.venv\Scripts\python nettoyage_donnees.py --entree PRSA_Data_20130301-20170228 --sortie data
.\.venv\Scripts\python verifier_donnees.py --donnees data
.\.venv\Scripts\python scripts\auditer_nettoyage.py
.\.venv\Scripts\python entrainer_previsionniste.py
.\.venv\Scripts\python entrainer_calibrateur.py
$env:RAHIL_LLM_PROVIDER='disabled'
.\.venv\Scripts\python main.py --e5
Remove-Item Env:RAHIL_LLM_PROVIDER
```

Le mode déterministe de l'expérience annuelle E5 est explicitement signalé;
le Recommandeur LLM réel est testé séparément. `main.py --e5` produit les résultats
annuels courants. La comparaison appariée avant/après est dans
`resultats/comparaison_correction_causale.json` et `CORRECTION_NETTOYAGE_CAUSAL.md`.

## Livrables et protocole

- `notebooks/01_EDA.ipynb` à `05_SHAP_Explainability.ipynb` : analyses exécutées en français.
- `rahil/features.py`, `rahil/models.py`, `entrainer_previsionniste.py` : variables communes et apprentissage.
- `models/previsionniste.joblib` : modèles retenus par horizon, ordre des variables, stations, quantiles des résidus et provenance.
- `models/xgboost_rahil.joblib`, `models/prophet_rahil.joblib` : candidats réellement entraînés.
- `resultats/E2_prevision.json` : validation, test, mesures uniquement, stations, temps et couverture.
- `resultats/E3_detection_pics.json`, `outputs/rahil/erreurs_pics.csv` : deux définitions séparées et erreurs de classification.
- `resultats/E4_preparation.json` : comparaison hors ligne brute/calibrée et proposition de contrat non appliquée.
- `figures/rahil_*.png`, `resultats/SHAP_*` : explications globales et individuelles.
- `forecast.csv` : 24 lignes conformes, cycle du 10 avril 2016 à midi.
- `tests/`, `.audit/`, `resultats/integration_rahil.json` : contrôles et journaux vérifiables.
- `INTEGRATION_RAHIL.md`, `RAPPORT_TECHNIQUE_RAHIL.md` : intégration et discussion scientifique.

Les dates de validation sont internes au split train. Les cibles sont purgées à
48 h des frontières. La sélection du modèle utilise décembre 2015 et janvier
2016; février 2016 sert uniquement aux intervalles. Le test commence en mars
2016. Les modèles ne sont pas réentraînés après sélection afin de conserver la
calibration indépendante des résidus.

Le nettoyage causal v2 remplace les fenêtres centrées et les remplissages utilisant
le futur par des statistiques strictement passées, des stations à t et la dernière
valeur connue. Les températures négatives sont conservées. Les tests de préfixe
et de perturbation future ont été exécutés sur les données réelles. Les codes
`pm25_flag` sont désormais : 0 mesuré, 1 spatial, 2 dernière valeur connue.
La qualité d'estimation et l'impact sur les modèles sont mesurés séparément;
voir `RAPPORT_QUALITE_CAUSAL.md` et `CORRECTION_NETTOYAGE_CAUSAL.md`.
