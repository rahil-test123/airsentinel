# Rapport qualité des données - Nettoyage causal v2

Projet 31 - Zineb et Rahil - mise à jour autorisée du 1er décembre 2026. Beijing Multi-Site Air Quality (UCI). Les données historiques sont rejouées; les quatre capteurs bas coût sont simulés.

## Structure et provenance

420,768 lignes, 12 stations officielles, 35 064 heures par station, mars 2013 à février 2017, heure locale de Pékin UTC+8. Noms et ordre des 28 colonnes, split et seuil de pic 75 conservés. Les 12 CSV UCI originaux sont identifiés par SHA256 dans journal_nettoyage.json. La graine 42, les paramètres et le code de simulation sont inchangés.

## Règle causale

Pour traiter une heure t, seules les observations aux heures <=t sont autorisées. Les autres stations à t peuvent être utilisées. Le test du préfixe compare le nettoyage tronqué au nettoyage complet; la perturbation du futur vérifie séparément que le passé reste identique.

## Corrections appliquées

Détection des pics isolés à partir de la médiane des six heures précédentes, décalée de 1 h. Critères simultanés conservés : valeur >4 fois cette médiane, écart >150 et >3 fois la médiane des autres stations à t. Un blocage est détecté seulement à partir de la douzième heure déjà écoulée, pour une valeur >10.

Complétion : estimation spatiale contemporaine, avec rapport station/ville sur les 30 jours strictement précédents; puis dernière valeur connue. Le rapport utilise un report du dernier rapport valide et 1 si le passé est insuffisant. Aucune observation future n’est utilisée. Les divisions par zéro sont protégées.

Température et point de rosée : un écart spatial additif passé remplace le rapport, inadapté aux valeurs signées proches de zéro. Les valeurs négatives sont conservées. Le minimum de température est -19.9 °C; celui du point de rosée -43.4 °C.

La borne finale à zéro concerne seulement les variables physiquement non négatives. Les estimations spatiales dépassant les seuils fixes du vérificateur sont rejetées, puis remplacées par le passé connu : {'pm25': 0, 'pm10': 3, 'so2': 0, 'no2': 0, 'co': 18, 'o3': 0, 'rain': 0, 'wind_speed': 0}. Aucune borne n’est apprise sur l’ensemble futur. Si ni source contemporaine ni passé n’existe, le script échoue explicitement avant écriture au lieu de fabriquer une valeur.

## Nouvelle provenance PM2.5

|   Code | Signification           |   Pourcentage |
|-------:|:------------------------|--------------:|
|      0 | Mesuré, conservé        |       97.8993 |
|      1 | Estimation spatiale à t |        1.8697 |
|      2 | Dernière valeur connue  |        0.231  |

## Qualité de la complétion : comparaison appariée

24 trous par station et par durée, 12 stations, graine 42; observations test réellement mesurées, acceptées par les deux filtres; entrée commune préparée uniquement par le filtre causal; mêmes trous pour les deux méthodes, masquage avant estimation des paramètres de complétion.

|   Trou h | Méthode   |   Heures cachées |   MAE µg/m³ |    RMSE |     R² |
|---------:|:----------|-----------------:|------------:|--------:|-------:|
|        2 | ancienne  |              576 |      9.5511 | 17.6017 | 0.9455 |
|        2 | causale   |              576 |     14.9542 | 25.3767 | 0.8868 |
|       24 | ancienne  |             6912 |     14.1223 | 26.9933 | 0.9143 |
|       24 | causale   |             6912 |     14.2412 | 27.673  | 0.9099 |

Test de la complétion uniquement. Les anciens chiffres 7.4 et 12.9 proviennent d’un protocole initial non fourni et restent indicatifs; la comparaison appariée exécutée ici est celle à retenir.

La complétion de trous courts est moins précise lorsqu’elle ne connaît plus leur borne future. C’est le coût mesuré de la causalité. L’effet sur la prévision est évalué séparément après réentraînement, et non supposé nul parce que seule une petite part des données est complétée.

## Contrôles exécutés

verifier_donnees.py : tous les contrôles passent, y compris 420 768 lignes, absence de doublons et de trous dans les colonnes utiles, mesures flag=0 inchangées, plages physiques, split chronologique et simulation. Le script renvoie un code non nul en cas d’échec. Recherche des trois méthodes interdites : aucune occurrence dans le script corrigé.

| coupure             |   lignes_comparees | identique   |
|:--------------------|-------------------:|:------------|
| 2013-03-04 12:00:00 |               1020 | True        |
| 2016-03-01 00:00:00 |             315660 | True        |

La perturbation des valeurs futures après le 1er décembre 2015 laisse toutes les valeurs nettoyées antérieures inchangées. Le code et la graine de simulation sont comparés à la version initiale et identiques.

## Source et reproductibilité

UCI, Beijing Multi-Site Air Quality, DOI 10.24432/C5RK5G, licence CC BY 4.0. https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data

Commandes : python nettoyage_donnees.py --entree PRSA_Data_20130301-20170228 --sortie data ; python verifier_donnees.py --donnees data ; python scripts/auditer_nettoyage.py. L’ancienne version complète est conservée dans livrables/projet31_rahil_avant_correction_20261201.zip.
