# AirSentinel — Rapport final commun

## 01 · AirSentinel

Surveillance et prévision de la qualité de l’air par un système multi-agents

Projet 31 · IA agentique · Master DSBD/IA · Faculté des Sciences Ben M’Sik

Rahil Msouhli et Zineb · Encadrement : Pr. Chemlal · Décembre 2026

Version commune complète : prévision PM2.5 à +24 h et +48 h, calibration, contrôle des conseils et mémoire persistante.

Périmètre expérimental : douze stations UCI de Pékin, observations horaires de mars 2013 à février 2017, cinq capteurs bas coût simulés. Les données historiques servent à une évaluation reproductible. La collecte API constitue une voie séparée, dont l’accès OpenAQ reste à authentifier.

Les résultats sont calculés à partir des fichiers de la version livrée. Aucun capteur simulé n’est présenté comme un instrument réel et aucune prévision historique n’est présentée comme une observation actuelle.

![AirSentinel](figures/rahil_eda_temps.png)


## 02 · Résumé et contributions

AirSentinel associe un système de prévision à un contrôle explicite des données et des conseils. Le Collecteur construit une fenêtre disponible à la date du cycle. Le Calibrateur corrige les capteurs simulés et décide de leur maintien, exclusion ou recalibration. Le Prévisionniste produit des concentrations et des intervalles. Le Recommandeur rédige un conseil que le Critique peut rejeter. Le Superviseur choisit la suite du traitement et demande une validation humaine pour le niveau très élevé.

La contribution scientifique comprend un nettoyage sans fuite temporelle, une simulation de capteurs indépendante des modèles de calibration, des seuils de décision appris sur la validation, une comparaison de modèles de prévision sélectionnés sur cinq saisons et des explications SHAP. Sans information future, la meilleure MAE est de 50,1 µg/m³ à +24 h ; une expérience avec une météo prévue simulée (observations futures bruitées) l’abaisse à 32,4, ce qui reste à confirmer avec de vraies prévisions météo. La contribution commune ajoute une mémoire SQLite, la pause native de LangGraph pour la validation humaine, reprise après redémarrage, et un transfert expérimental des capteurs calibrés vers leur station voisine.

Zineb porte la préparation, la calibration et l’orchestration initiale. Rahil porte les variables de prévision, la comparaison des modèles, l’explicabilité, le Recommandeur et l’interface. Les expériences de transfert, l’intégration et les livrables sont communs. Le système démontre les mécanismes de décision ; il ne constitue pas un service de santé publique validé.

Abstract. AirSentinel combines causal preprocessing, direct PM2.5 forecasts and a decision graph. Experiments use historical Beijing observations and explicitly simulated low-cost sensors. Without future information the best MAE is 50.1 µg/m³ at +24 h; an experiment with simulated weather forecasts (noisy future observations) reaches 32.4, still to be confirmed with real forecasts. Persistent storage supports audit and human approval after restart. Model forecasts, simulated measurements and external weather products remain distinct. Results support controlled comparisons rather than claims of operational deployment.


## 03 · Organisation du rapport

La lecture suit le chemin des données jusqu’à la décision. Les sections 4 à 10 décrivent le périmètre, les observations, le nettoyage et les simulations. Les sections 11 à 18 couvrent la calibration, les variables, les partitions et les prévisions. Les sections 19 à 23 présentent les expériences de détection et d’orchestration. Les dernières sections traitent du LLM, de SQLite, de l’interface, de la collecte, de la reproductibilité et des limites.

Toutes les expériences ont été relancées sur la version finale (simulation v3, modèles v3). Les résultats sont dans E1_calibration.json et E1_complet.json, E2_prevision.json, E3_detection_pics.json, E3_seuil15_journalier.json, E4_complet.json et E5_complet.json. Les nombres affichés dans ce document sont lus dans ces fichiers au moment de la génération. Les résultats des versions précédentes sont archivés dans resultats/historique pour la traçabilité.

La fiche décrit une cible plus large que les données effectivement disponibles. Le rapport traite les adaptations comme des limites explicites : Pékin plutôt que Casablanca, capteurs simulés, historique UCI, horaires internes locaux avec exports UTC. La livraison technique ne remplace pas la validation pédagogique de ces adaptations.

| Sections | Contenu |
|---|---|
| 4–10 | Données, causalité et capteurs simulés |
| 11–18 | Calibration et prévision |
| 19–23 | E3, E4, graphe et E5 |
| 24–28 | LLM, mémoire, interface et installation |
| 29–30 | Limites, conclusion et références |


## 04 · Objectifs et conformité à la fiche

Le problème retenu est double : anticiper une concentration à des horizons définis et éviter de diffuser un conseil fondé sur des données douteuses ou un texte incohérent. Un pipeline linéaire peut produire un résultat même quand une étape échoue. Le graphe conditionnel permet de réessayer une collecte, exclure un capteur, demander une réécriture ou conserver un conseil en attente.

La fiche demande des stations officielles et au moins cinq capteurs bas coût avec un historique commun, des sources OpenAQ/Open-Meteo, une comparaison EPA/régression/XGBoost et une mémoire SQLite. La version livrée couvre les mécanismes logiciels et les expériences sur cinq séries simulées. Elle ne fournit pas cinq appareils physiques ni une preuve d’historique commun de six mois pour un réseau OpenAQ récent. Ce point ne peut être résolu par l’ajout d’une série artificielle.

La collecte actuelle et le rejeu historique constituent deux usages distincts de la même interface. La disponibilité d’une API ne suffit pas à autoriser le modèle de 2013–2017 sur de nouvelles stations : les caractéristiques, les unités, la fenêtre et la dérive de distribution doivent être contrôlées. L’accès OpenAQ authentifié doit encore être activé avec une clé personnelle.

| Exigence | Traitement |
|---|---|
| Six rôles agentiques | Implémentés et intégrés |
| ≥ 5 capteurs | Cinq simulés, modèle d’erreur indépendant ; adaptation à faire accepter |
| Sources externes | Connecteurs ; météo réellement récupérée ; clé OpenAQ absente |
| Mémoire SQLite | Cycles, décisions, mémoire des agents, pause LangGraph |
| Rapport et démonstration | Supports joints ; limites visibles |


## 05 · Données de référence et couverture spatiale

Le jeu UCI Beijing Multi-Site Air Quality rassemble douze stations et quatre années d’observations horaires, du 1er mars 2013 au 28 février 2017. Il contient le PM2.5, d’autres polluants et des variables météorologiques. Le choix de ce jeu fournit des fenêtres longues, plusieurs saisons et une vérité de référence commune aux expériences. Il ne permet pas d’évaluer directement un déploiement actuel au Maroc.

Les stations urbaines et périurbaines sont identifiées par un nom stable et des coordonnées. Cette identité entre dans les variables catégorielles de prévision ; le modèle n’est donc pas directement applicable à une station inconnue. L’inférence historique exige les douze stations à l’heure du cycle. Une mesure manquante est traitée par le protocole causal de nettoyage et reste identifiée par un indicateur de provenance.

La conservation des fichiers bruts permet de reproduire les transformations. Les empreintes SHA256 relient les données nettoyées aux modèles entraînés. Les quatre séries bas coût initiales n’ont pas été réécrites lors de l’ajout du cinquième capteur. Le rapport distingue une mesure UCI, une estimation de complétion et une valeur simulée.

| Station | Zone |
|---|---|
| Aotizhongxin | urbaine |
| Changping | periurbaine |
| Dingling | periurbaine |
| Dongsi | urbaine |
| Guanyuan | urbaine |
| Gucheng | urbaine |
| Huairou | periurbaine |
| Nongzhanguan | urbaine |
| Shunyi | periurbaine |
| Tiantan | urbaine |
| Wanliu | urbaine |
| Wanshouxigong | urbaine |


## 06 · Exploration temporelle

L’analyse descriptive compare l’évolution mensuelle, les profils horaires et les différences saisonnières. Ces graphiques servent à repérer des changements d’échelle et des épisodes élevés ; ils ne prouvent pas un effet causal d’une activité particulière. Les concentrations sont asymétriques et quelques événements importants pèsent fortement sur les erreurs quadratiques.

Les profils agrégés utilisent l’ensemble du jeu uniquement à des fins descriptives. Ils ne fournissent ni seuil appris sur le test ni statistique de remplissage pour une heure passée. Les variables du modèle sont recalculées par station sur une fenêtre qui se termine à l’origine de prévision. Cette séparation entre exploration et transformation opérationnelle est nécessaire pour conserver une évaluation honnête.

Le test couvre une année entière afin d’exposer les modèles aux différentes saisons. Les heures voisines sont corrélées : un grand effectif de lignes ne signifie pas autant d’observations indépendantes. Les comparaisons avant/après nettoyage utilisent aussi des blocs hebdomadaires pour quantifier l’incertitude de la différence de MAE.

![Exploration temporelle](figures/rahil_eda_cycles.png)


## 07 · Distribution et différences entre stations

Les stations n’ont pas la même distribution de PM2.5. La médiane, la dispersion et la fréquence des épisodes élevés varient spatialement. Une erreur globale peut donc masquer un modèle utile sur certaines stations et faible sur d’autres. Les résultats E2 comportent des scores par station, en plus des indicateurs agrégés.

La transformation log(1+PM2.5) est utilisée dans l’exploration pour rendre l’asymétrie visible ; elle n’est pas assimilée à une correction instrumentale. Les sorties finales sont exprimées dans l’unité physique µg/m³. Les coordonnées décrivent une position de station et ne sont pas une mesure de l’exposition personnelle des citoyens.

La simulation place les capteurs près de cinq stations. Cette proximité crée une référence expérimentale commode, mais ne reproduit pas les différences réelles de rue, d’altitude ou d’environnement immédiat. Les résultats de calibration mesurent la capacité à retrouver la station voisine dans le simulateur. Ils ne valident pas une précision instrumentale générale.

![Distribution et différences entre stations](figures/rahil_eda_stations.png)


## 08 · Nettoyage strictement causal

La règle du nettoyage est explicite : pour une heure t, seules les valeurs d’heures inférieures ou égales à t peuvent être utilisées. Les autres stations à la même heure sont autorisées dans le protocole historique, qui suppose leur disponibilité contemporaine. Un déploiement réel devrait aussi contrôler leur date de réception, car date de mesure et date de disponibilité peuvent différer.

La détection d’un pic isolé compare la mesure à la médiane des six heures précédentes, calculée après un décalage d’une heure. Les critères d’écart supérieur à 150 µg/m³ et de rapport supérieur à trois fois la médiane des autres stations sont conservés. Le blocage est évalué par le nombre de répétitions déjà écoulées : on ne peut pas connaître à l’avance la longueur finale d’une séquence constante.

Les valeurs manquantes sont estimées d’abord à partir de la médiane des autres stations à t et d’un rapport appris sur le passé. En l’absence de source spatiale, seule la dernière valeur connue est disponible. La direction du vent utilise un remplissage vers l’avant. La température et le point de rosée conservent leurs valeurs négatives physiquement plausibles.

```text
Pic : mediane = serie.shift(1).rolling(6, min_periods=3).median()
Blocage : duree_ecoulee = groupe.cumcount() + 1
Rapport : rolling("30D", min_periods=48).median().shift(1)
Completement : estimation_spatiale, puis derniere_valeur_connue
Aucune interpolation vers le futur ; aucun remplissage arriere
```


## 09 · Contrôle de la complétion et de la fuite

Deux contrôles vérifient le caractère causal. Le premier nettoie un préfixe temporel et le compare aux mêmes lignes du nettoyage complet. Le second perturbe les valeurs futures et vérifie que le passé reste identique. Ces tests détectent une dépendance à l’avenir même lorsqu’un score de prévision semble plausible.

La qualité de complétion est évaluée en cachant de vraies mesures selon un protocole apparié. Les anciennes et nouvelles méthodes reçoivent les mêmes trous et sont comparées à la même vérité. Les chiffres 7,4 et 12,9 de l’ancien rapport provenaient d’un autre protocole ; ils ne constituent pas une comparaison contrôlée avec les résultats ci-dessous.

La correction dégrade l’estimation des trous courts, car elle supprime l’accès à la valeur de sortie du trou. Sur les trous longs, la différence est plus faible. Cette perte de précision est le coût d’une méthode applicable sans futur. Le marqueur pm25_flag vaut 0 pour une mesure conservée, 1 pour une estimation spatiale et 2 pour la dernière valeur connue.

Sur les mêmes cibles mesurées, les différences de MAE de prévision avant/après nettoyage sont très petites : environ −0,0006 à +24 h et +0,0031 à +48 h. Les intervalles par blocs hebdomadaires comprennent zéro. Les conclusions sont donc étayées par une comparaison appariée plutôt que par le seul faible taux de complétion.

| Trous masqués | n | MAE ancienne | MAE causale | R² causal |
|---|---|---|---|---|
| 2 heures | 576 | 9,55 | 14,95 | 0,887 |
| 24 heures | 6 912 | 14,12 | 14,24 | 0,910 |


## 10 · Simulation des cinq capteurs bas coût

Les données UCI ne contiennent pas de réseau de capteurs bas coût. Cinq séries sont donc simulées près de cinq stations officielles. Pour éviter une évaluation circulaire, le simulateur v3 utilise un modèle d’erreur physique différent de toutes les formes que le Calibrateur peut apprendre : l’effet de l’humidité ne commence qu’au-delà de 35 %, la réponse est légèrement sous-linéaire, la température agit sur le gain, et chaque capteur a ses propres paramètres, sa dérive, son bruit et son décalage.

Deux pannes connues permettent d’évaluer la détection : un encrassement de LC_Guanyuan pendant trois semaines et une valeur bloquée de LC_Changping pendant trois jours. Une dérive progressive est ajoutée sur LC_Wanliu dans l’expérience E5. La colonne sim_fault contient la vérité du scénario et n’est jamais transmise aux agents pour décider.

Les trous de mesure et les pannes sont tirés avec la même graine que dans la version précédente, ce qui garde des scénarios comparables. Le nettoyage des stations officielles n’est pas modifié : l’empreinte SHA256 de reference_clean.csv est identique. Les conclusions restent dépendantes des défauts simulés ; une validation sur appareils physiques pourrait conduire à d’autres choix.

```text
brut = C × gain × f_humidite × f_non_lineaire × f_temperature × (1 + derive × annees) × bruit + decalage
f_humidite      = 1 + kappa × max(HR − 0,35 ; 0)^1,3 / (1 − HR)
f_non_lineaire  = (C / 50)^(gamma − 1)
f_temperature   = 1 + beta_t × (T − 15)
Paramètres propres à chaque capteur (kappa, gamma, beta_t, gain, dérive, décalage)
```


## 11 · Méthodes de calibration

Le Calibrateur compare cinq méthodes : aucune correction, régression linéaire simple, régression avec un terme d’humidité, régression polynomiale avec humidité et température, et XGBoost. Les modèles sont appris par capteur. La sélection utilise une validation chronologique avant mars 2016 ; le test (mars 2016 – février 2017) n’intervient jamais dans le choix. Un filtre robuste réduit l’effet des anomalies d’apprentissage sans utiliser sim_fault.

Le modèle polynomial reste une régression linéaire sur des variables construites : mesure brute, terme hygrométrique, humidité relative, température et produits entre la mesure brute et les puissances de l’humidité. Cette forme approche l’effet réel simulé sans le copier : le seuil de 35 % et l’exposant 1,3 ne lui sont pas donnés.

Les seuils de décision ne sont plus fixés à la main. L’erreur relative tolérée vaut deux fois le 99e percentile de l’erreur médiane sur 48 heures observée en validation. La bande « normale » du biais propre est apprise sur les percentiles 2,5 et 97,5 de la validation. Seule la bande de panne (biais inférieur à 0,67 ou supérieur à 1,5) reste une règle fixe et documentée.

La formule EPA de Barkjohn et al. (2021) sert de référence de transfert : elle a été développée pour des PurpleAir (sortie cf_1). Les séries simulées ne sont pas des mesures cf_1 ; ce résultat ne permet pas de juger la formule EPA en général.

```text
Simple      : PM = a × brut + b
Humidite    : X = [brut, brut × HR²/(1−HR), HR, T]
Polynomiale : X = [brut, brut × HR²/(1−HR), HR, T, brut×HR, brut×HR², brut×HR^4, brut×T]
EPA 2021    : PM = max(0 ; 0,524 × cf1 − 0,0862 × HR + 5,75)
Choix       : plus faible MAE sur la validation chronologique
```


## 12 · E1 : résultats sur cinq capteurs

L’évaluation hors pannes porte sur 41 828 lignes de test et cinq capteurs simulés. La méthode retenue sur validation est la régression polynomiale avec humidité et température (MAE de test 8,08 µg/m³, contre 41,77 sans correction). XGBoost obtient un score proche (8,09) ; les deux méthodes sont équivalentes sur ce test et la règle de sélection n’est pas modifiée après coup.

Un test plus exigeant évalue chaque capteur avec un modèle appris uniquement sur les quatre autres, comme pour un capteur installé sans période de co-localisation. La MAE moyenne passe alors à 12,69 µg/m³ pour la méthode polynomiale, 12,71 pour la régression avec humidité et 12,26 pour XGBoost. La perte de précision par rapport au modèle propre mesure l’intérêt d’une co-localisation initiale.

La détection des pannes utilise les seuils appris. L’encrassement est signalé sur 96,6 % de ses heures, après 17 heures. La valeur bloquée est signalée sur 76,4 % de ses heures, après 11 heures, le temps de constater la répétition. Les fausses alertes concernent 0,24 % des heures hors panne (protocole à quatre capteurs, E1_calibration.json).

| Méthode | MAE | RMSE | R² |
|---|---|---|---|
| Sans correction | 41,77 | 73,88 | 0,210 |
| Régression simple | 16,17 | 26,55 | 0,898 |
| Régression + humidité | 8,55 | 14,24 | 0,971 |
| Polynomiale (humidité, temp.) | 8,08 | 13,49 | 0,974 |
| XGBoost | 8,09 | 13,95 | 0,972 |
| EPA (transfert) | 19,69 | 33,50 | 0,838 |

![E1 : résultats sur cinq capteurs](figures/complet_E1.png)


## 13 · Fiabilité, exclusion, recalibration et repli

La fiabilité est une fonction de l’erreur relative médiane des dernières heures face à la station voisine, comprise entre zéro et un ; le seuil d’erreur est celui appris en validation. Une valeur bloquée sur six mesures brutes reçoit une fiabilité nulle. Une panne, une dérive progressive et un effet météorologique commun appellent des décisions différentes.

Le biais propre compare le capteur aux autres capteurs après retrait de leur biais commun. Un biais hors de la bande de panne conduit à l’exclusion et à une demande de maintenance. Une dérive stable, observée deux cycles de suite, peut déclencher une correction multiplicative si la fiabilité s’améliore. Si un capteur redevient cohérent, il est réintégré.

Deux situations dégradées sont prévues. Si la station voisine d’un capteur est indisponible, le Calibrateur utilise la station officielle la plus proche dans un rayon de 15 km et l’indique dans le journal. Avec moins de trois capteurs comparables, le biais commun ne peut pas être estimé de façon fiable : le Calibrateur le note et se limite à la comparaison avec la référence. Si aucune source bas coût n’est utilisable, le système revient aux stations officielles.

| Observation | Décision |
|---|---|
| Valeur bloquée / biais hors bande de panne | Exclusion, maintenance |
| Dérive propre stable, répétée | Recalibration si amélioration vérifiée |
| Déviation commune des capteurs | Surveillance, pas de correction propre |
| Retour à un comportement normal | Réintégration |
| Station voisine absente | Station officielle la plus proche (≤ 15 km) |
| Moins de trois capteurs | Comparaison limitée à la référence |
| Sources bas coût inutilisables | Repli sur les stations officielles |


## 14 · Variables de prévision

Les modèles prédisent directement la cible à t+24 ou t+48 à partir d’informations connues à t. Les variables de base comprennent la concentration actuelle, les retards d’une, vingt-quatre et quarante-huit heures, les statistiques glissantes sur vingt-quatre heures, la météo observée, le temps cyclique et l’identité de la station.

Les variables étendues ajoutent la pollution régionale (moyenne des douze stations à t), les variations récentes, les extrêmes sur 24 heures, les tendances de la météo, les composantes u et v du vent, la pluie cumulée et les autres polluants mesurés (CO, NO2, PM10, O3, SO2).

Le modèle retenu utilise aussi la prévision météo pour l’heure cible : température, humidité, point de rosée, pression, vent et pluie prévus, ainsi que leurs moyennes sur la fenêtre de prévision. En fonctionnement réel, ces valeurs viendraient d’Open-Meteo. Pour le rejeu historique, aucune archive de prévisions n’est disponible : elles sont simulées à partir des observations futures auxquelles on ajoute une erreur réaliste (erreur régionale persistante, part propre à chaque station, écart-type de 2 °C sur la température à +24 h, multiplié par 1,35 à +48 h). Le modèle ne voit donc jamais la météo réelle future.

Les indicateurs de qualité, les étiquettes peak et split et la vérité des pannes restent interdits. Un test vérifie qu’une modification des observations postérieures à t ne change aucune variable.

| Famille | Exemples |
|---|---|
| Historique PM2.5 | t, t−1, t−24, t−48, moyenne et dispersion 24 h |
| Étendues | Pollution régionale, tendances, vent u/v, autres polluants |
| Météo prévue | prev_humidity, prev_dewpoint, prev_moy_temperature, prev_moy_rain_sum |
| Temps et lieu | Heure, jour, mois, station, coordonnées |
| Interdit | split, peak, pm25_flag, vérité des pannes |


## 15 · Découpage chronologique et sélection sur cinq saisons

La sélection utilise cinq plis saisonniers à origine glissante : hiver 2014-15, printemps, été et automne 2015, hiver 2015-16. Pour chaque pli, les modèles sont appris sur les origines dont la cible à +48 h précède le début du pli, puis évalués sur le pli. Le modèle retenu est celui dont la MAE moyenne sur les cinq saisons est la plus faible. Un modèle ne peut donc plus être choisi sur un seul hiver.

Les erreurs obtenues sur ces cinq plis, toutes hors entraînement, couvrent une année complète. Elles servent à régler les intervalles de prévision. Le modèle retenu est ensuite ré-entraîné une seule fois sur toutes les origines dont la cible précède le 1er mars 2016.

Le test couvre mars 2016 – février 2017 et n’est évalué qu’une fois, après tous les choix. Les mêmes origines sont utilisées pour tous les modèles et les deux horizons. Le fichier de provenance enregistre les empreintes des données, les versions des bibliothèques, les variables et la règle de sélection.

| Partition | Rôle | Origines |
|---|---|---|
| Pli hiver 2014-15 | Sélection et intervalles | 25 344 |
| Pli printemps 2015 | Sélection et intervalles | 25 920 |
| Pli ete 2015 | Sélection et intervalles | 25 920 |
| Pli automne 2015 | Sélection et intervalles | 25 632 |
| Pli hiver 2015-16 | Sélection et intervalles | 25 632 |
| Ré-entraînement final | Avant le 1er mars 2016 | 314 496 |
| Test | Mars 2016 – février 2017 | 104 544 |


## 16 · Modèles comparés

La persistance prévoit la dernière concentration connue ; c’est la référence à battre. XGBoost apprend des interactions non linéaires entre historique, météo observée et calendrier. Prophet est utilisé comme modèle direct par station et par horizon, avec une tendance plate et les observations disponibles à t comme régresseurs.

Le quatrième candidat, XGBoost avec météo prévue, reçoit les variables étendues et la prévision météo de l’heure cible. Cette information est disponible en pratique au moment de la prévision. Elle est importante pour le PM2.5 : la dispersion dépend surtout du vent, de l’humidité et de la pluie des heures à venir.

Un évaluateur exact accélère l’inférence de Prophet ; sa sortie est vérifiée contre Prophet.predict. Le choix du modèle dépend uniquement de la MAE moyenne sur les cinq saisons. Les graines sont fixées pour rendre l’apprentissage reproductible.

![Modèles comparés](figures/rahil_e2_comparaison.png)


## 17 · E2 : prévision horaire

Deux résultats doivent être distingués. Le résultat vérifiable, obtenu uniquement avec des informations réellement disponibles à t, est celui de XGBoost sans météo prévue : MAE de 50,12 µg/m³ à +24 h (R² 0,22) et de 57,33 µg/m³ à +48 h (R² 0,04), contre 57,65 et 72,99 pour la persistance. Prophet donne des scores proches.

Le second résultat est une expérience simulée. Aucune archive de prévisions météo n’existe pour Pékin en 2013–2017 : la « météo prévue » est construite à partir des observations météo futures, auxquelles on ajoute un bruit réaliste. Dans cette expérience, XGBoost avec météo prévue obtient une MAE de 32,42 à +24 h et de 37,66 à +48 h. Ce score indique le gain possible avec une vraie prévision météo de qualité comparable ; il ne constitue pas une performance mesurée sur des prévisions réelles.

La qualité de cette météo simulée est donc testée. Le modèle, appris avec le niveau d’erreur normal, est évalué avec une météo parfaite puis avec une erreur doublée : la MAE passe de 30,83 à 36,58 à +24 h, et de 33,26 à 45,32 à +48 h. Le gain dépend donc directement de la qualité de la prévision météo. Une validation avec des archives de prévisions réelles (par exemple Open-Meteo pour une période récente) reste nécessaire avant toute conclusion opérationnelle.

| Modèle | Horizon | MAE 5 saisons | MAE test | RMSE test | R² test |
|---|---|---|---|---|---|
| Persistance | 24 | 55,97 | 57,65 | 87,57 | -0,125 |
| Persistance | 48 | 72,63 | 72,99 | 103,67 | -0,580 |
| XGBoost | 24 | 52,76 | 50,12 | 72,94 | 0,219 |
| XGBoost | 48 | 64,40 | 57,33 | 80,83 | 0,039 |
| Prophet | 24 | 54,51 | 50,67 | 71,64 | 0,247 |
| Prophet | 48 | 63,73 | 56,74 | 78,14 | 0,102 |
| XGBoost + météo simulée | 24 | 34,34 | 32,42 | 50,73 | 0,622 |
| XGBoost + météo simulée | 48 | 40,51 | 37,66 | 55,92 | 0,540 |


## 18 · Incertitude et interprétation du modèle

Les intervalles à 90 % sont des intervalles conformes réglés par classe de niveau prévu : faible, moyen et élevé. Les erreurs élevées étant plus fréquentes pour les fortes concentrations, chaque classe reçoit son propre rayon, calculé sur les 128 448 erreurs hors entraînement des cinq saisons. Sur le test, la couverture est de 89,8 % à +24 h et de 91,3 % à +48 h.

Par classe, la couverture à +24 h va de 88,1 % à 91,3 %. Les intervalles restent larges (124 µg/m³ en moyenne à +24 h) : une prévision au-dessus d’un seuil ne signifie pas que le dépassement est certain. La couverture est empirique ; l’autocorrélation empêche toute garantie formelle.

SHAP (TreeExplainer) explique le modèle retenu. Les variables les plus influentes sont l’humidité et le point de rosée prévus, le point de rosée actuel, la température moyenne prévue, la pollution régionale et la pluie prévue. Ce classement décrit le fonctionnement du modèle ; il ne prouve pas un effet causal. Les explications de Prophet et de XGBoost sans météo restent disponibles dans l’interface.

![Incertitude et interprétation du modèle](figures/complet_SHAP_top8.png)


## 19 · E3 : dépassement horaire au seuil de 75

Le contrat des agents impose peak=1 quand la concentration horaire prévue dépasse strictement 75 µg/m³. La qualité de cette détection est mesurée avec des indicateurs qui ne dépendent pas de la fréquence des dépassements : exactitude équilibrée, coefficient de corrélation de Matthews (MCC) et aire sous la courbe ROC. Une règle qui répond toujours « dépassement » obtient MCC = 0 et une exactitude équilibrée de 0,5.

Sans météo prévue, XGBoost obtient un MCC de 0,33 à +24 h. Dans l’expérience avec météo simulée, le modèle détecte 81 % des dépassements avec une précision de 74 % ; le MCC vaut 0,63 et l’aire ROC 0,91. Les résultats à +48 h sont plus faibles mais restent nettement au-dessus de la règle triviale.

Les matrices de confusion et les faux négatifs sont conservés dans le fichier de résultats. Une politique d’alerte réelle devrait fixer le coût relatif d’une alerte manquée et d’une fausse alerte avec les responsables concernés.

| Modèle | Horizon | F1 | Exact. équil. | MCC | ROC-AUC |
|---|---|---|---|---|---|
| Persistance | 24 | 0,538 | 0,634 | 0,267 | 0,698 |
| XGBoost | 24 | 0,606 | 0,672 | 0,332 | 0,733 |
| Prophet | 24 | 0,604 | 0,667 | 0,322 | 0,726 |
| XGBoost + météo simulée | 24 | 0,772 | 0,820 | 0,630 | 0,906 |
| Toujours « dépassement » | 24 | 0,539 | 0,500 | 0,000 | 0,500 |
| Persistance | 48 | 0,414 | 0,537 | 0,073 | 0,548 |
| XGBoost | 48 | 0,531 | 0,602 | 0,196 | 0,635 |
| Prophet | 48 | 0,547 | 0,597 | 0,191 | 0,641 |
| XGBoost + météo simulée | 48 | 0,727 | 0,784 | 0,548 | 0,873 |
| Toujours « dépassement » | 48 | 0,536 | 0,500 | 0,000 | 0,500 |


## 20 · E3 : moyenne sur 24 heures et seuil de 15

Pour le seuil de 15 µg/m³ de la fiche, des modèles dédiés prédisent la moyenne des vingt-quatre heures se terminant à t+h. On ne transforme pas une prévision horaire isolée en moyenne. Les modèles journaliers suivent le même protocole : cinq saisons pour la sélection, ré-entraînement final, test unique.

À Pékin, environ 89 % des moyennes du test dépassent 15. Le F1 est donc trompeur : une règle qui annonce toujours un dépassement obtient déjà un F1 de 0,94. Le MCC et l’exactitude équilibrée corrigent ce biais.

Dans l’expérience avec météo simulée, le modèle obtient un MCC de 0,56 à +24 h et de 0,32 à +48 h. Sans météo prévue, les modèles restent faibles à +48 h (MCC proche de zéro pour XGBoost). La détection de ce seuil bas est donc réelle à +24 h et limitée à +48 h.

| Modèle | Horizon | MAE moy. 24 h | Exact. équil. | MCC | ROC-AUC |
|---|---|---|---|---|---|
| Persistance | 24 | 44,55 | 0,607 | 0,214 | 0,691 |
| XGBoost | 24 | 29,89 | 0,569 | 0,266 | 0,886 |
| Prophet | 24 | 30,83 | 0,595 | 0,308 | 0,872 |
| XGBoost + météo simulée | 24 | 20,27 | 0,733 | 0,557 | 0,946 |
| Toujours « dépassement » | 24 | — | 0,500 | 0,000 | 0,500 |
| Persistance | 48 | 61,73 | 0,536 | 0,071 | 0,546 |
| XGBoost | 48 | 47,34 | 0,498 | -0,016 | 0,573 |
| Prophet | 48 | 46,63 | 0,517 | 0,108 | 0,550 |
| XGBoost + météo simulée | 48 | 31,53 | 0,600 | 0,321 | 0,872 |
| Toujours « dépassement » | 48 | — | 0,500 | 0,000 | 0,500 |

![E3 : moyenne sur 24 heures et seuil de 15](figures/complet_E3_journalier.png)


## 21 · E4 : intérêt de la calibration pour prévoir

L’ablation remplace la série PM2.5 de chacune des cinq stations voisines par le capteur brut ou calibré. Les variables historiques sont recalculées ; la météo et la météo prévue simulée restent identiques dans les trois bras. Les écarts entre bras mesurent donc l’effet des capteurs, pas celui de la météo. Les trois bras (stations officielles, capteurs bruts, capteurs calibrés) partagent 43 371 origines. Les pertes courtes sont propagées au plus trois heures, sans utiliser le futur.

Avec les capteurs bruts, la MAE horaire à +24 h passe de 32,40 (stations officielles) à 34,78 µg/m³. Avec les capteurs calibrés, elle revient à 32,63. Pour la moyenne sur 24 heures, l’écart est plus net : 25,85 avec les capteurs bruts contre 20,87 après calibration, pour 20,42 avec les stations.

La calibration permet donc d’utiliser les capteurs presque comme des stations officielles pour la prévision. L’effet reste limité à cinq stations sur douze et à des capteurs simulés ; la vérité utilisée est celle de la station voisine, pas celle du point exact du capteur.

| Source | Horizon | MAE horaire | MCC horaire (75) | MAE moy. 24 h | MCC moy. 24 h (15) |
|---|---|---|---|---|---|
| Stations officielles | 24 | 32,40 | 0,626 | 20,42 | 0,555 |
| Stations officielles | 48 | 37,81 | 0,544 | 31,79 | 0,308 |
| Capteurs bruts | 24 | 34,78 | 0,609 | 25,85 | 0,514 |
| Capteurs bruts | 48 | 39,04 | 0,532 | 33,46 | 0,296 |
| Capteurs calibrés | 24 | 32,63 | 0,624 | 20,87 | 0,557 |
| Capteurs calibrés | 48 | 37,84 | 0,544 | 31,84 | 0,305 |

![E4 : intérêt de la calibration pour prévoir](figures/complet_E4.png)


## 22 · Architecture du système multi-agents

Le graphe LangGraph transporte un état partagé. Les agents utilisent des outils déterministes pour lire les fenêtres, calculer la fiabilité, inférer les modèles et vérifier les messages. Le comportement agentique apparaît dans les embranchements et les décisions tracées : re-collecte, exclusion, recalibration, retour vers un auteur, attente humaine ou repli.

Le Collecteur élargit la période de lecture quand la proportion de trous dépasse 30 %, avec au maximum deux essais. Le Calibrateur évalue la fenêtre et met à jour sa mémoire. Le contrôle du Superviseur constate les sources utilisables. Le Prévisionniste produit les deux horizons, puis le Recommandeur et le Critique traitent le conseil à +24 h.

Une prévision invalide peut être renvoyée au Prévisionniste. Un conseil rejeté peut être réécrit deux fois. Si les essais sont épuisés, le système diffuse seulement un message prudent fondé sur les mesures courantes, identifié comme repli. Le graphe ne publie pas un conseil de prévision non vérifié. Si la prévision météo manque à l’heure du cycle, le Prévisionniste utilise un modèle de secours sans météo prévue (XGBoost), avec ses propres intervalles réglés sur les cinq saisons, et l’indique dans le journal.

```text
Collecteur -> Calibrateur -> Controle -> Previsionniste
                                      -> Recommandeur -> Critique
Conseil rejete      : Critique -> Recommandeur (maximum 2 reecritures)
Prevision invalide : Critique -> Previsionniste (maximum 1 nouvel essai)
Risque tres eleve  : Validation humaine -> Publication ou Refus
Essais epuises     : Repli prudent fonde sur les mesures
```


## 23 · E5 : effet des boucles sur une année

Les deux bras rejouent une année de test, avec un cycle toutes les six heures, soit 1 460 cycles par configuration. Les cinq capteurs simulés, la dérive injectée de +30 % sur Wanliu et les erreurs de conseil sont identiques. La graine de l’injection de conseil est fixée à un. La source de prévision calibrée est disponible dans les deux bras ; la différence est le contrôle des agents et leurs boucles.

Le Recommandeur utilise un secours déterministe explicitement configuré pour cette ablation. Ce choix permet de reproduire les erreurs injectées et d’isoler la capacité du Critique à les empêcher d’atteindre la publication. Il ne mesure pas la fréquence spontanée d’erreur d’un LLM ni la qualité linguistique de ses conseils. Ces aspects sont testés séparément sur une exécution réelle.

Les validations humaines de cette expérience automatisée sont des réponses positives simulées. L’interface et la reprise SQLite sont vérifiées séparément avec une décision explicite. Les durées enregistrées ont été mesurées sous charge concurrente : elles servent à tracer l’exécution, pas à comparer des architectures matérielles.

| Indicateur | Sans boucles | Avec boucles |
|---|---|---|
| Cycles | 1460 | 1460 |
| MAE capteurs (µg/m³) | 10.509 | 7.485 |
| Conseils faux publiés | 275 | 0 |
| Erreurs de conseil injectées | 275 | 275 |
| Mesures très fausses publiées | 226 | 38 |
| Exclusions | 0 | 10 |
| Recalibrations | 0 | 15 |
| Réintégrations | 0 | 10 |


## 24 · Recommandeur et relecture LLM réelle

Le Recommandeur utilise Ollama localement avec qwen2.5:1.5b. Les niveaux de risque et les chiffres restent calculés par les outils ; le LLM rédige deux messages structurés, destinés au grand public et aux personnes sensibles. Le schéma JSON, la longueur et le vocabulaire sont contrôlés. Le modèle reçoit les raisons d’un rejet pour réécrire son message.

Le Critique applique toujours les règles indépendantes : cohérence du niveau, chiffres issus des prévisions, intervalle plausible, présence des deux messages et absence de prescription. La version complète peut ajouter une relecture par un second appel local au LLM. Le verdict doit être un booléen JSON strict ; une chaîne de caractères comme "false" n’est pas acceptée comme un verdict.

Un échec réseau ou un format invalide est signalé. Le Recommandeur peut utiliser un texte déterministe identifié comme secours ; le Critique conserve ses règles si la relecture locale est indisponible. La provenance affichée distingue ces cas. Aucun appel payant n’est activé pour les validations de la livraison.

La preuve réelle est produite par scripts/verifier_systeme_complet.py sur un poste où Ollama fonctionne : erreur volontaire, rejet, réécriture par le LLM, relecture locale, puis pause et reprise après redémarrage. Le fichier produit contient les empreintes des modèles ; il n’est affiché ici que s’il correspond aux modèles actuels. Un exemple réussi ne constitue pas une évaluation statistique complète des hallucinations. Les garanties du projet reposent d’abord sur les règles explicites et la possibilité de ne pas publier.

| Contrôle (scripts/verifier_systeme_complet.py) | Attendu |
|---|---|
| Auteur du conseil | Recommandeur (LLM Ollama : qwen2.5:1.5b) |
| Erreur injectée | Rejetée par le Critique, puis réécrite |
| Relecture | LLM Ollama : verdict booléen |
| Risque très élevé | Pause LangGraph, reprise après redémarrage, publié après décision |


## 25 · Mémoire SQLite et validation persistante

La base SQLite enregistre les cycles, les décisions ordonnées et la mémoire des agents. L’état est sérialisé en JSON, avec traitement explicite des tableaux et des dates. Les écritures d’un cycle et de sa mémoire sont transactionnelles. Le journal WAL permet de lire les données pendant une écriture. La base reste locale et est exclue du dépôt Git.

Un profil sépare les démonstrations indépendantes. Au redémarrage, les exclusions, facteurs de correction, soupçons et dernière heure sont restaurés. Un cycle en attente conserve son brouillon sans conseil publié. Il peut être rechargé puis validé ou refusé explicitement. Une décision ne peut pas être appliquée deux fois à un cycle déjà traité.

La validation humaine utilise le mécanisme natif de LangGraph : le nœud de validation appelle interrupt(), le graphe s’arrête et son état est sauvegardé par un SqliteSaver. La décision humaine est transmise par Command(resume=…) et le graphe reprend exactement au même nœud, sans relancer le Recommandeur. Avant la reprise, le cycle est réservé par une transaction SQLite (BEGIN IMMEDIATE) : deux décisions simultanées sur le même cycle sont impossibles.

La preuve de redémarrage utilise un véritable épisode de risque très élevé, puis deux instances distinctes du système. Le statut reste en attente entre les instances et devient publié seulement après la décision explicite de la procédure de vérification.

| Table | Rôle |
|---|---|
| cycles | Heure, profil, statut et état complet |
| decisions | Ordre, auteur, décision et justification |
| memoire_agents | Exclusions, corrections, soupçons et dernière heure |
| checkpoints (LangGraph) | État du graphe en pause, repris après décision |


## 26 · Interface et démonstration

L’interface Streamlit présente d’abord la carte du réseau, les paramètres du cycle et les scores historiques. Le menu choisit un scénario, une date et une heure de Pékin. Le mode de robustesse regroupe les injections d’erreur, la dérive, les cycles successifs, la source de prévision et la relecture LLM supplémentaire.

Après exécution, les onglets montrent la carte, les prévisions avec intervalles, les décisions, le parcours des agents, la calibration, l’évaluation et SHAP. Les conseils en attente sont distincts des conseils publiés. Le bouton de reprise recharge une analyse persistée du profil. L’export UTC fournit un contrat compatible avec la fiche tout en conservant l’export historique.

La carte utilise un fond OpenStreetMap ; si la connexion n’est pas disponible le jour de la soutenance, elle bascule sur un plan hors ligne qui garde les positions des stations et des capteurs. Une présentation sobre privilégie les unités, la date des données et la provenance. Le mode Collecte actuelle montre les observations OpenAQ disponibles et la météo de modèle. Il n’affiche pas de prévision historique déguisée en prévision actuelle. La démonstration de secours doit montrer au moins un rejet et une attente humaine, en indiquant que les observations sont rejouées.

![Interface et démonstration](.audit/interface_20261202/accueil.png)


## 27 · Collecte OpenAQ et météo externe

Le connecteur OpenAQ v3 utilise une clé personnelle placée dans .env et transmise dans un en-tête HTTPS. La recherche de stations conserve les identifiants de la source. La lecture des moyennes horaires parcourt les pages et contrôle le paramètre PM2.5 et l’unité µg/m³. Un indice AQI ne peut pas remplacer une concentration sans conversion validée.

Les dates sont normalisées en UTC. Les observations horaires d’OpenAQ décrivent la fin d’un intervalle : cette convention est conservée. Les mesures négatives, non finies ou hors de la période demandée ne sont pas ingérées. Les erreurs d’authentification et de quota sont explicites. Les mesures enregistrées localement sont dédupliquées par source, capteur et heure.

La collecte météo Open-Meteo a été exécutée réellement. Le fichier reçu contient les heures passées disponibles dans la réponse ; les heures futures ne sont pas présentées comme observations actuelles. La nature est affichée : sorties de modèles météorologiques ou réanalyse, pas mesure instrumentale locale. Leur usage dans un modèle opérationnel exigerait aussi un contrôle de la date d’émission.

Aucune clé OpenAQ personnelle n’était disponible pendant la finalisation. Les tests du client utilisent des réponses contrôlées ; ils ne constituent pas une collecte authentifiée de stations actuelles. Il reste à configurer la clé, vérifier les instruments et licences, puis démontrer la couverture commune et la correspondance avec les stations du modèle. Les prévisions sur données actuelles restent désactivées.

```text
python collecter_donnees.py --meteo
python collecter_donnees.py --stations
python collecter_donnees.py --capteur ID_CAPTEUR
# Bornes explicites : --debut 2026-11-01T00:00:00Z --fin ...
# OPENAQ_API_KEY dans .env ; jamais dans les URLs ou dans Git
```


## 28 · Contrats, installation et reproductibilité

Le contrat interne historique utilise les heures locales de Pékin et les colonnes du système initial. Le nouveau contrat exporté utilise UTC et des noms explicites : timestamp, sensor_id, horizon, prevision, valeur_basse, valeur_haute, pic et cible_utc. La conversion change le fuseau, pas l’instant. Le fichier data/sample.csv donne une semaine de mesures dans le format d’échange.

L’environnement principal utilise Python 3.13.5 avec des dépendances figées (requirements-lock.txt). La suite de tests a aussi été exécutée sous Python 3.11, version demandée par la fiche, avec requirements.txt. Le dépôt fournit les scripts, modèles et données de démonstration. Les secrets, bases locales et environnements virtuels sont exclus ; les clés API restent dans .env.

Les tests vérifient la causalité, les partitions, les contrats, la parité Prophet, les conseils, les boucles, la sérialisation SQLite, la reprise humaine, les unités API et le comportement de l’interface. Les validations réelles du LLM et de la météo restent distinctes des tests à réponses simulées. Les résultats XML et les empreintes des artefacts permettent de retracer la livraison.

```text
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt   # Python 3.12+
# Python 3.11 : pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py

python lancer_systeme.py --heure "2016-04-10 12:00"
python lancer_systeme.py --source calibre --critique-llm
python -m pytest -q
```


## 29 · Limites et conclusion

AirSentinel démontre un système de décision reproductible sur des données historiques et des défauts simulés. Le nettoyage n’utilise pas le futur. Avec les seules informations disponibles à t, la meilleure prévision obtient une MAE de 50,12 µg/m³ à +24 h et 57,33 à +48 h (R² 0,22 et 0,04) : la prévision à +48 h reste peu précise. Les intervalles sont larges.

L’expérience avec une météo prévue simulée (observations futures bruitées) abaisse la MAE à 32,42 et 37,66. Elle montre l’intérêt d’intégrer une prévision météo, mais ce n’est pas une performance mesurée : la qualité réelle d’une prévision Open-Meteo sur Pékin en 2016 n’est pas connue. Le système fonctionne sans elle grâce au modèle de secours.

Les cinq capteurs sont simulés près de stations connues. Le simulateur v3 est indépendant des formes de calibration, mais il ne reproduit pas toute la complexité d’un vrai appareil. La formule EPA est appliquée hors de son contexte matériel. Le transfert des capteurs calibrés reste une expérience sur stations voisines.

Les boucles montrent leur intérêt sur les scénarios injectés : elles empêchent des données ou des conseils erronés d’atteindre la publication. SQLite et la pause native de LangGraph assurent la traçabilité et la reprise de la validation humaine. La suite consiste à activer la collecte OpenAQ avec une clé personnelle, réunir de vrais capteurs et valider les modèles sur des observations récentes avant tout usage opérationnel.


## 30 · Références et preuves de livraison

UCI Machine Learning Repository. Beijing Multi-Site Air Quality. Dataset 501 ; DOI 10.24432/C5RK5G. Source des observations historiques et description des variables. https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data

Barkjohn, K. K., Gantt, B. et Clements, A. L. (2021). Development and application of a United States-wide correction for PM2.5 data collected with the PurpleAir sensor. Atmospheric Measurement Techniques, 14, 4617–4637. https://amt.copernicus.org/articles/14/4617/2021/

Organisation mondiale de la Santé (2021). WHO global air quality guidelines. Le niveau de quinze est défini pour une moyenne sur vingt-quatre heures ; son usage ici est un diagnostic de dépassement glissant. https://www.who.int/publications/i/item/9789240034228

OpenAQ. Documentation API v3, ressources Measurements et Dates, times and timezones. https://docs.openaq.org/resources/measurements ; https://docs.openaq.org/using-the-api/dates-datetimes

Open-Meteo. Documentation des API météo et météo historique. https://open-meteo.com/en/docs ; https://open-meteo.com/en/docs/historical-weather-api

Pièces vérifiables : resultats/E1_complet.json, E2_prevision.json, E3_seuil15_journalier.json, E4_complet.json, E5_complet.json ; validation_systeme_complet.json (produit avec Ollama) ; tests_finaux.xml, tests_python311.xml ; audit_nettoyage_causal.json ; models/ ; notebooks/01 à 05 ; data/sample.csv.

Les documents techniques antérieurs restent joints pour l’audit du nettoyage et l’historique des résultats. Le présent rapport commun précise le périmètre de la version AirSentinel et les limites qui restent à lever avec des données réelles.
