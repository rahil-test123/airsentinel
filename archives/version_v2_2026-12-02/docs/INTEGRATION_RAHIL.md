# Intégration Rahil / Zineb - Nettoyage causal v2

Mise à jour autorisée le 1er décembre 2026, branche `codex/nettoyage-causal`.
L'archive `livrables/projet31_rahil_avant_correction_20261201.zip` conserve
intégralement la livraison antérieure, y compris données, modèles et résultats.

## Périmètre autorisé et conservation

La première intégration préservait le nettoyage et les artefacts de Zineb.
L'utilisatrice a ensuite explicitement autorisé la correction causale et la
régénération des données, modèles, expériences et documents. Cette autorisation
est tracée dans `.audit/correction_20261201/autorisation.json`.

Le **code des agents**, les règles, le Superviseur, `main.py`, le script
d'entraînement du Calibrateur et les démos restent inchangés. Douze fichiers de
code/contrat sont protégés par SHA256 dans `.audit/protected_hashes.json` et
vérifiés par les tests. Les scripts de nettoyage/vérification, les données,
modèles et figures ont été mis à jour dans le périmètre autorisé. Les anciens
résultats restent dans `resultats/historique/` et dans l'archive de sauvegarde.

## Nettoyage causal

Les 12 CSV UCI originaux sont conservés dans `PRSA_Data_20130301-20170228/`.
Les noms et l'ordre des colonnes, les timestamps locaux UTC+8, la colonne
`split`, les paramètres de simulation, la graine 42 et le seuil 75 sont conservés.

- Pic isolé : médiane des six heures précédentes, décalée de 1 h; critères
  >4 fois cette médiane, écart >150 et >3 fois les autres stations maintenus.
- Blocage : seule la durée déjà écoulée compte; retrait à partir de la
  douzième observation identique et au-dessus de 10.
- Complétion : stations à t et rapport calculé sur les 30 jours strictement
  antérieurs, puis dernière valeur connue. La direction du vent est également
  traitée sans recours à une observation suivante.
- Température et point de rosée : valeurs négatives conservées et écart spatial
  additif passé pour éviter les rapports instables autour de zéro.
- Divisions par zéro protégées. Les estimations spatiales hors plages fixes
  du vérificateur sont rejetées au profit du passé connu. Aucune borne n'est
  calculée sur tout le dataset. Sans source à t ni passé, échec explicite avant
  écriture, sans fabrication d'une valeur.

`pm25_flag` signifie désormais : **0 mesuré, 1 spatial, 2 dernière valeur connue**.
Le journal, le vérificateur, les notebooks et les rapports utilisent ces codes.

L'audit compare deux préfixes réels au nettoyage complet et modifie ensuite les
valeurs futures : les sorties antérieures restent identiques. Il vérifie aussi
l'identité du code de simulation et de ses paramètres. La comparaison de
complétion masque les mêmes vraies valeurs avant calcul des paramètres pour
les deux méthodes. Les résultats sont dans `resultats/audit_nettoyage_causal.json`.

## Contrat du Prévisionniste inchangé

`AgentPrevisionniste.run(self, etat)` reçoit toujours `heure`, `fenetre_ref` et le
journal. Il charge `models/previsionniste.joblib`, filtre toute observation
future, utilise au plus 72 h et exige 49 observations horaires par station.
Il renvoie exactement 24 lignes et les 11 colonnes du contrat, avec les horizons
24/48, les bornes [0,1000], les intervalles issus des résidus de validation et
`peak=int(pm25_pred>75)`. Les valeurs ne sont pas arrondies avant ce calcul.

Les modèles ont été réentraînés sur la référence causale avec les mêmes dates,
graines et hyperparamètres. L'inférence des Prophet plats/additifs évalue leur
forme linéaire exacte dans `rahil/models.py`, sans changer les agents. La parité
avec `Prophet.predict` est testée sur les deux horizons et les 12 stations à
une tolérance de 1e-6, en conservant les arrondis float32 du prétraitement.
Cette optimisation permet les replays annuels; elle n'est pas un modèle de
substitution.

Le bundle enregistre les variables, stations, modèles sélectionnés, quantiles,
versions de bibliothèques, empreinte de la référence, version du nettoyage et
empreintes des CSV UCI. Les cibles sont purgées de 48 h aux frontières : fit
avant décembre 2015, sélection décembre-janvier, calibration février, test
mars 2016-février 2017. Aucune cible d'ajustement n'entre dans le test.

## Contrat du Recommandeur inchangé

Le niveau provient toujours de `resume_previsions`; la concentration de ville
est une **médiane**. Le dictionnaire `conseil` garde ses sept clés. L'auteur et
le journal distinguent Ollama réellement appelé du secours déterministe.
Le prompt reçoit les raisons du Critique lors d'une réécriture. Le JSON, les
publics, les nombres, les durées et la longueur sont contrôlés. Le Critique
reste le validateur indépendant avant publication. L'injection d'erreur du
premier essai est conservée. Les clés restent dans `.env`; aucun appel payant
n'est nécessaire ou effectué pour ces travaux.

Les replays annuels E5 utilisent explicitement le secours déterministe pour
isoler les boucles. Une expérience LLM réelle distincte vérifie la génération,
le rejet et la réécriture. Les validations humaines des tests sont des
simulations; l'accord automatique de démonstration est signalé.

## Calibration, E1, E4 et E5

`entrainer_calibrateur.py` original est exécuté sur les données causales. La
provenance du nouveau modèle est enregistrée dans
`models/calibrateur_provenance.json` : dates de sélection/réentraînement, filtre
`split=train`, empreintes du modèle, des données et du script exécuté.

E4 reste une expérience **hors ligne**, avec les mêmes origines pour les deux
bras brut/calibré et les stations officielles comme cibles. L'interface en ligne
`fenetre_ref` n'est pas étendue silencieusement. La proposition d'une source
facultative versionnée `fenetre_pm25_capteurs` reste à valider avec Zineb avant
toute application. Le modèle en ligne ne revendique donc pas un bénéfice des
capteurs calibrés.

E5 est relancée sur l'année complète, avant et après correction, avec les mêmes
agents de Rahil, le même pas de 6 h et la même graine d'erreurs injectées.
Les résultats initiaux avec agents provisoires restent distincts. La comparaison
est dans `resultats/comparaison_correction_causale.json`. Les durées observées
sous charge concurrente sont indicatives, sans conclusion de benchmark.

## Dashboard et validation

L'unique `app.py` conserve scénarios, carte, capteurs, journal, graphe et porte
humaine. Il expose les résultats réentraînés, la comparaison causale, E2/E3/E4
et SHAP. Les données historiques et capteurs simulés sont explicitement signalés.
Seuls les conseils validés et effectivement publiés portent ce statut.

Le seuil horaire du contrat et la définition journalière restent séparés.
`resume_previsions` liste les stations à >=75 tandis que le champ `peak`
contractuel utilise >75; cette frontière est conservée et documentée.
