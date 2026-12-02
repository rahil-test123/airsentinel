# AirSentinel

Surveillance et prévision de la qualité de l’air par un système multi-agents.
Projet 31, Master DSBD/IA. Contributions de Rahil Msouhli et Zineb.

## Lancer en trois commandes sous Windows

Depuis la racine du dépôt, avec Python **3.13.5** (version réellement testée) :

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

- Collecteur et contrôle de qualité, calibration, exclusion, recalibration et réintégration.
- Prévisions horaires +24/+48, comparaison persistance/XGBoost/Prophet et SHAP.
- Recommandeur Ollama, Critique déterministe et relecture locale supplémentaire.
- Graphe LangGraph, renvois bornés, refus de publication et repli explicite.
- SQLite : cycles, journal, mémoire des agents et reprise d’une validation après redémarrage.
- E1–E5, dont EPA exploratoire, modèles dédiés à la moyenne 24 h au seuil de 15 et E4 avec F1.
- Exports UTC de la fiche, sans modifier le contrat historique ni le seuil horaire 75.
- Collecteurs OpenAQ v3 et météo Open-Meteo ; mode de visualisation des données actuelles.

La source des prévisions se choisit dans « Tests de robustesse » : stations
officielles, ou capteurs calibrés avec repli officiel. Ce dernier mode est un
**transfert expérimental** vers les stations voisines. Les scores E2 décrivent le
mode officiel ; E4 décrit séparément le transfert.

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
sa clé dans `OPENAQ_API_KEY` dans `.env`. Aucune clé personnelle n’était disponible
pendant la livraison : les tests du client ne prouvent pas une collecte authentifiée.

```powershell
.\.venv\Scripts\python collecter_donnees.py --meteo
.\.venv\Scripts\python collecter_donnees.py --stations
.\.venv\Scripts\python collecter_donnees.py --capteur IDENTIFIANT_PM25
```

Les observations sont dédupliquées en SQLite, horodatées en UTC et vérifiées en
µg/m³. Le mode actuel n’active pas les modèles historiques : il faut contrôler les
stations, les dates de disponibilité, la météo, la couverture et la validité récente
du modèle. Cinq séries simulées ne remplacent pas cinq capteurs physiques si ceux-ci
sont exigés par l’encadrant.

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
La régénération causale initiale s’effectue avec `nettoyage_donnees.py`, puis les
scripts d’entraînement. Les anciens artefacts à quatre capteurs sont conservés ;
les extensions produisent des fichiers distincts dans `data/complet` et `resultats`.

## Livrables

- `output/pdf/Rapport_Final_AirSentinel.pdf` : rapport commun et limites.
- `docs/RAPPORT_FINAL_AIRSENTINEL.md` : source éditable du rapport.
- `docs/SOUTENANCE.md` : déroulé et questions de préparation.
- `docs/DEMONSTRATION.md` : scénario de trois minutes.
- `output/video/AirSentinel_demo_3min.mp4` : démonstration de secours, sans voix et légendée.
- `resultats/tests_finaux.xml` : contrôle de la version complète.
- `resultats/validation_systeme_complet.json` : LLM réel et reprise humaine réelle.
- `resultats/E1_complet.json`, `E3_seuil15_journalier.json`, `E4_complet.json`, `E5_complet.json`.
- `docs/CONFORMITE.md` : état des exigences et adaptations à faire accepter.

La présentation modifiable est conservée dans Spaces ; son lien figure dans
`docs/SOUTENANCE.md`. La vidéo MP4 est fournie dans l’archive de livraison.

## Sources

UCI Beijing Multi-Site Air Quality, DOI 10.24432/C5RK5G, CC BY 4.0 :
<https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data>.
Calibration EPA de référence : Barkjohn et al. (2021),
<https://amt.copernicus.org/articles/14/4617/2021/> ; formule PurpleAir cf_1 appliquée
ici hors domaine instrumental vérifié, à titre exploratoire.
API : <https://docs.openaq.org/> et <https://open-meteo.com/en/docs>.
