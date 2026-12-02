"""Rapport commun traçable : trente sections paginées, valeurs lues dans les résultats."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import xml.etree.ElementTree as ET
from html import escape
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle,Image,Preformatted

ROOT=Path(__file__).resolve().parents[1]


def load(name):return json.loads((ROOT/'resultats'/name).read_text(encoding='utf-8'))


def figures(e1,e3,e4):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    names=list(e1['test_hors_pannes']);values=[e1['test_hors_pannes'][n]['MAE'] for n in names]
    fig,ax=plt.subplots(figsize=(9,3.4))
    labels=['Sans correction','Régression simple','Régression + humidité','XGBoost','EPA (transfert)']
    ax.barh(labels,values,color=['#AAB4BE','#667D8C','#087F8C','#28536B','#B0753C'])
    ax.set(xlabel='MAE sur le test (µg/m³)',title='E1 : cinq capteurs simulés, hors pannes')
    for i,v in enumerate(values):ax.text(v+.35,i,f'{v:.2f}',va='center')
    fig.tight_layout();fig.savefig(ROOT/'figures/complet_E1.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    for ax,h in zip(axes,['24','48']):
        data=e3['horizons'][h];ax.bar(list(data),[v['test']['F1'] for v in data.values()],color=['#AAB4BE','#28536B','#087F8C'])
        baseline=e3['reference_toujours_depassement'][h]['F1'];ax.axhline(baseline,color='#B0753C',ls='--',label='Toujours dépassement')
        ax.set(title=f'Moyenne 24 h terminant à +{h} h',ylabel='F1, seuil 15 µg/m³',ylim=(.85,.96));ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'figures/complet_E3_journalier.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    for ax,target,label in zip(axes,['horaire','journalier_15'],['Concentration horaire','Moyenne glissante 24 h']):
        for i,source in enumerate(['brut','calibre']):
            ax.bar([0+i*.32,1+i*.32],[e4['resultats'][source][str(h)][target]['MAE'] for h in [24,48]],width=.3,label=source,color=['#AAB4BE','#087F8C'][i])
        ax.set(xticks=[.16,1.16],xticklabels=['+24 h','+48 h'],ylabel='MAE (µg/m³)',title=label);ax.legend()
    fig.tight_layout();fig.savefig(ROOT/'figures/complet_E4.png');plt.close(fig)
    shap=pd.read_csv(ROOT/'resultats/SHAP_prophet_importance_24.csv').head(8).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,4))
    ax.barh(shap.variable,shap.mean_abs_shap,color='#087F8C')
    ax.set(xlabel='Moyenne des contributions absolues (µg/m³)',title='Prophet +24 h : huit variables principales')
    fig.tight_layout();fig.savefig(ROOT/'figures/complet_SHAP_top8.png');plt.close(fig)


def build():
    e1,e2,e3,e4=map(load,['E1_complet.json','E2_prevision.json','E3_seuil15_journalier.json','E4_complet.json'])
    old3=load('E3_detection_pics.json');e5=load('E5_complet.json')
    quality=load('comparaison_correction_causale.json')
    validation=load('validation_systeme_complet.json')
    figures(e1,e3,e4)
    pages=[]
    def page(title,body,table=None,figure=None,code=None):pages.append(dict(title=title,body=body,table=table,figure=figure,code=code))
    page('AirSentinel',[
        'Surveillance et prévision de la qualité de l’air par un système multi-agents',
        'Projet 31 · IA agentique · Master DSBD/IA · Faculté des Sciences Ben M’Sik',
        'Rahil Msouhli et Zineb · Encadrement : Pr. Chemlal · Décembre 2026',
        'Version commune complète : prévision PM2.5 à +24 h et +48 h, calibration, contrôle des conseils et mémoire persistante.',
        'Périmètre expérimental : douze stations UCI de Pékin, observations horaires de mars 2013 à février 2017, cinq capteurs bas coût simulés. Les données historiques servent à une évaluation reproductible. La collecte API constitue une voie séparée, dont l’accès OpenAQ reste à authentifier.',
        'Les résultats sont calculés à partir des fichiers de la version livrée. Aucun capteur simulé n’est présenté comme un instrument réel et aucune prévision historique n’est présentée comme une observation actuelle.'
    ],figure='figures/rahil_eda_temps.png')
    page('Résumé et contributions',[
        'AirSentinel associe un système de prévision à un contrôle explicite des données et des conseils. Le Collecteur construit une fenêtre disponible à la date du cycle. Le Calibrateur corrige les capteurs simulés et décide de leur maintien, exclusion ou recalibration. Le Prévisionniste produit des concentrations et des intervalles. Le Recommandeur rédige un conseil que le Critique peut rejeter. Le Superviseur choisit la suite du traitement et demande une validation humaine pour le niveau très élevé.',
        'La contribution scientifique comprend une correction des fuites temporelles du nettoyage, une comparaison chronologique persistance/XGBoost/Prophet et des explications SHAP. La contribution commune ajoute une mémoire SQLite, la reprise des conseils en attente après redémarrage et un transfert expérimental des capteurs calibrés vers leur station voisine. Les comparaisons utilisent des origines communes pour éviter qu’un changement de couverture explique à lui seul les différences.',
        'Zineb porte la préparation, la calibration et l’orchestration initiale. Rahil porte les variables de prévision, la comparaison des modèles, l’explicabilité, le Recommandeur et l’interface. Les expériences de transfert, l’intégration et les livrables sont communs. Le système démontre les mécanismes de décision ; il ne constitue pas un service de santé publique validé.',
        'Abstract. AirSentinel combines causal preprocessing, direct PM2.5 forecasts and a decision graph. Experiments use historical Beijing observations and explicitly simulated low-cost sensors. Persistent storage supports audit and human approval after restart. Model forecasts, simulated measurements and external weather products remain distinct. Results support controlled comparisons rather than claims of operational deployment.'
    ])
    page('Organisation du rapport',[
        'La lecture suit le chemin des données jusqu’à la décision. Les sections 4 à 10 décrivent le périmètre, les observations, le nettoyage et les simulations. Les sections 11 à 18 couvrent la calibration, les variables, les partitions et les prévisions. Les sections 19 à 23 présentent les expériences de détection et d’orchestration. Les dernières sections traitent du LLM, de SQLite, de l’interface, de la collecte, de la reproductibilité et des limites.',
        'Les fichiers E1 à E5 initiaux sont conservés pour ne pas effacer la comparaison à quatre capteurs. Les compléments portent des noms distincts : E1_complet.json, E3_seuil15_journalier.json, E4_complet.json et E5_complet.json. Les modèles de concentration horaire restent ceux de la version causale ; les modèles de moyenne sur 24 heures sont entraînés séparément. Les nombres affichés dans ce document proviennent de ces fichiers JSON.',
        'La fiche décrit une cible plus large que les données effectivement disponibles. Le rapport traite les adaptations comme des limites explicites : Pékin plutôt que Casablanca, capteurs simulés, historique UCI, horaires internes locaux avec exports UTC. La livraison technique ne remplace pas la validation pédagogique de ces adaptations.'
    ],table=[['Sections','Contenu'],['4–10','Données, causalité et capteurs simulés'],['11–18','Calibration et prévision'],['19–23','E3, E4, graphe et E5'],['24–28','LLM, mémoire, interface et installation'],['29–30','Limites, conclusion et références']])
    page('Objectifs et conformité à la fiche',[
        'Le problème retenu est double : anticiper une concentration à des horizons définis et éviter de diffuser un conseil fondé sur des données douteuses ou un texte incohérent. Un pipeline linéaire peut produire un résultat même quand une étape échoue. Le graphe conditionnel permet de réessayer une collecte, exclure un capteur, demander une réécriture ou conserver un conseil en attente.',
        'La fiche demande des stations officielles et au moins cinq capteurs bas coût avec un historique commun, des sources OpenAQ/Open-Meteo, une comparaison EPA/régression/XGBoost et une mémoire SQLite. La version livrée couvre les mécanismes logiciels et les expériences sur cinq séries simulées. Elle ne fournit pas cinq appareils physiques ni une preuve d’historique commun de six mois pour un réseau OpenAQ récent. Ce point ne peut être résolu par l’ajout d’une série artificielle.',
        'La collecte actuelle et le rejeu historique constituent deux usages distincts de la même interface. La disponibilité d’une API ne suffit pas à autoriser le modèle de 2013–2017 sur de nouvelles stations : les caractéristiques, les unités, la fenêtre et la dérive de distribution doivent être contrôlées. L’accès OpenAQ authentifié doit encore être activé avec une clé personnelle.'
    ],table=[['Exigence','Traitement'],['Six rôles agentiques','Implémentés et intégrés'],['≥ 5 capteurs','Cinq simulés ; adaptation à faire accepter'],['Sources externes','Connecteurs ; météo réellement récupérée ; clé OpenAQ absente'],['Mémoire SQLite','Cycles, décisions, états et reprise humaine'],['Rapport et démonstration','Supports joints ; limites visibles']])
    page('Données de référence et couverture spatiale',[
        'Le jeu UCI Beijing Multi-Site Air Quality rassemble douze stations et quatre années d’observations horaires, du 1er mars 2013 au 28 février 2017. Il contient le PM2.5, d’autres polluants et des variables météorologiques. Le choix de ce jeu fournit des fenêtres longues, plusieurs saisons et une vérité de référence commune aux expériences. Il ne permet pas d’évaluer directement un déploiement actuel au Maroc.',
        'Les stations urbaines et périurbaines sont identifiées par un nom stable et des coordonnées. Cette identité entre dans les variables catégorielles de prévision ; le modèle n’est donc pas directement applicable à une station inconnue. L’inférence historique exige les douze stations à l’heure du cycle. Une mesure manquante est traitée par le protocole causal de nettoyage et reste identifiée par un indicateur de provenance.',
        'La conservation des fichiers bruts permet de reproduire les transformations. Les empreintes SHA256 relient les données nettoyées aux modèles entraînés. Les quatre séries bas coût initiales n’ont pas été réécrites lors de l’ajout du cinquième capteur. Le rapport distingue une mesure UCI, une estimation de complétion et une valeur simulée.'
    ],table=[['Station','Zone'],*pd.read_csv(ROOT/'data/stations.csv')[['station','zone']].values.tolist()])
    page('Exploration temporelle',[
        'L’analyse descriptive compare l’évolution mensuelle, les profils horaires et les différences saisonnières. Ces graphiques servent à repérer des changements d’échelle et des épisodes élevés ; ils ne prouvent pas un effet causal d’une activité particulière. Les concentrations sont asymétriques et quelques événements importants pèsent fortement sur les erreurs quadratiques.',
        'Les profils agrégés utilisent l’ensemble du jeu uniquement à des fins descriptives. Ils ne fournissent ni seuil appris sur le test ni statistique de remplissage pour une heure passée. Les variables du modèle sont recalculées par station sur une fenêtre qui se termine à l’origine de prévision. Cette séparation entre exploration et transformation opérationnelle est nécessaire pour conserver une évaluation honnête.',
        'Le test couvre une année entière afin d’exposer les modèles aux différentes saisons. Les heures voisines sont corrélées : un grand effectif de lignes ne signifie pas autant d’observations indépendantes. Les comparaisons avant/après nettoyage utilisent aussi des blocs hebdomadaires pour quantifier l’incertitude de la différence de MAE.'
    ],figure='figures/rahil_eda_cycles.png')
    page('Distribution et différences entre stations',[
        'Les stations n’ont pas la même distribution de PM2.5. La médiane, la dispersion et la fréquence des épisodes élevés varient spatialement. Une erreur globale peut donc masquer un modèle utile sur certaines stations et faible sur d’autres. Les résultats E2 comportent des scores par station, en plus des indicateurs agrégés.',
        'La transformation log(1+PM2.5) est utilisée dans l’exploration pour rendre l’asymétrie visible ; elle n’est pas assimilée à une correction instrumentale. Les sorties finales sont exprimées dans l’unité physique µg/m³. Les coordonnées décrivent une position de station et ne sont pas une mesure de l’exposition personnelle des citoyens.',
        'La simulation place les capteurs près de cinq stations. Cette proximité crée une référence expérimentale commode, mais ne reproduit pas les différences réelles de rue, d’altitude ou d’environnement immédiat. Les résultats de calibration mesurent la capacité à retrouver la station voisine dans le simulateur. Ils ne valident pas une précision instrumentale générale.'
    ],figure='figures/rahil_eda_stations.png')
    page('Nettoyage strictement causal',[
        'La règle du nettoyage est explicite : pour une heure t, seules les valeurs d’heures inférieures ou égales à t peuvent être utilisées. Les autres stations à la même heure sont autorisées dans le protocole historique, qui suppose leur disponibilité contemporaine. Un déploiement réel devrait aussi contrôler leur date de réception, car date de mesure et date de disponibilité peuvent différer.',
        'La détection d’un pic isolé compare la mesure à la médiane des six heures précédentes, calculée après un décalage d’une heure. Les critères d’écart supérieur à 150 µg/m³ et de rapport supérieur à trois fois la médiane des autres stations sont conservés. Le blocage est évalué par le nombre de répétitions déjà écoulées : on ne peut pas connaître à l’avance la longueur finale d’une séquence constante.',
        'Les valeurs manquantes sont estimées d’abord à partir de la médiane des autres stations à t et d’un rapport appris sur le passé. En l’absence de source spatiale, seule la dernière valeur connue est disponible. La direction du vent utilise un remplissage vers l’avant. La température et le point de rosée conservent leurs valeurs négatives physiquement plausibles.'
    ],code='Pic : mediane = serie.shift(1).rolling(6, min_periods=3).median()\nBlocage : duree_ecoulee = groupe.cumcount() + 1\nRapport : rolling("30D", min_periods=48).median().shift(1)\nCompletement : estimation_spatiale, puis derniere_valeur_connue\nAucune interpolation vers le futur ; aucun remplissage arriere')
    page('Contrôle de la complétion et de la fuite',[
        'Deux contrôles vérifient le caractère causal. Le premier nettoie un préfixe temporel et le compare aux mêmes lignes du nettoyage complet. Le second perturbe les valeurs futures et vérifie que le passé reste identique. Ces tests détectent une dépendance à l’avenir même lorsqu’un score de prévision semble plausible.',
        'La qualité de complétion est évaluée en cachant de vraies mesures selon un protocole apparié. Les anciennes et nouvelles méthodes reçoivent les mêmes trous et sont comparées à la même vérité. Les chiffres 7,4 et 12,9 de l’ancien rapport provenaient d’un autre protocole ; ils ne constituent pas une comparaison contrôlée avec les résultats ci-dessous.',
        'La correction dégrade l’estimation des trous courts, car elle supprime l’accès à la valeur de sortie du trou. Sur les trous longs, la différence est plus faible. Cette perte de précision est le coût d’une méthode applicable sans futur. Le marqueur pm25_flag vaut 0 pour une mesure conservée, 1 pour une estimation spatiale et 2 pour la dernière valeur connue.',
        'Sur les mêmes cibles mesurées, les différences de MAE de prévision avant/après nettoyage sont très petites : environ −0,0006 à +24 h et +0,0031 à +48 h. Les intervalles par blocs hebdomadaires comprennent zéro. Les conclusions sont donc étayées par une comparaison appariée plutôt que par le seul faible taux de complétion.'
    ],table=[['Trous masqués','n','MAE ancienne','MAE causale','R² causal'],['2 heures','576','9,55','14,95','0,887'],['24 heures','6 912','14,12','14,24','0,910']])
    page('Simulation des cinq capteurs bas coût',[
        'Les données UCI ne contiennent pas de réseau de capteurs bas coût. Quatre séries initiales simulent une surestimation, un effet d’humidité, une dérive progressive, du bruit et des pertes. Deux pannes connues permettent d’évaluer la détection : encrassement et valeur bloquée. La colonne sim_fault contient la vérité du scénario et n’est jamais transmise au Collecteur pour décider.',
        'La version complète ajoute LC_Tiantan avec un flux aléatoire séparé de graine 42. Les mesures des quatre capteurs initiaux et le code du simulateur initial restent inchangés. Le cinquième capteur suit une station distincte, avec gain 1,20, décalage 2 µg/m³, dérive annuelle 1,2 %, bruit multiplicatif et pertes aléatoires de 3 %. Son fichier est séparé afin de vérifier la préservation des séries existantes.',
        'L’historique simulé est commun à celui des stations et dépasse six mois. Cela satisfait le besoin expérimental de séries appariées, mais ne remplace pas la condition de capteurs réels si celle-ci est imposée par l’encadrant. Les conclusions dépendent des défauts injectés ; une validation sur appareils physiques pourrait conduire à d’autres choix de calibration.'
    ],table=[['Capteur simulé','Station voisine'],['LC_Dongsi','Dongsi'],['LC_Guanyuan','Guanyuan'],['LC_Changping','Changping'],['LC_Wanliu','Wanliu'],['LC_Tiantan','Tiantan']])
    page('Méthodes de calibration',[
        'Le Calibrateur compare l’absence de correction, une régression linéaire simple, une régression tenant compte de l’humidité et XGBoost. Les modèles sont appris par capteur. La validation utilise les derniers mois de l’entraînement et le test est conservé après mars 2016. Un filtre robuste réduit l’effet des anomalies d’apprentissage sans utiliser sim_fault.',
        'La variable hygrométrique associe la mesure brute à RH²/(1−RH), avec une borne sur l’humidité relative exprimée entre zéro et un. Elle représente une forme d’augmentation optique liée à l’humidité dans le simulateur. Le modèle enrichi utilise aussi l’humidité et la température. La sélection automatique minimise la MAE de validation, pas celle du test.',
        'La formule EPA de Barkjohn et al. (2021) est ajoutée comme référence fixe : max(0, 0,524×PM_cf1 −0,0862×RH +5,75). Elle a été développée pour des PurpleAir et utilise la sortie cf_1. Les séries synthétiques du projet ne sont pas des mesures cf_1 vérifiées. Son application est donc une comparaison de transfert exploratoire, séparée de la sélection opérationnelle. On ne peut pas conclure à une mauvaise qualité générale de la formule EPA à partir de cette simulation.'
    ],code='Regression simple : PM_corrige = a * PM_brut + b\nHumidite : X = [PM_brut, PM_brut * rh**2 / (1-rh), RH, T]\nEPA 2021 : PM_corrige = max(0, 0.524*PM_cf1 - 0.0862*RH + 5.75)\nDecision : methode de plus faible MAE sur validation chronologique')
    page('E1 : résultats sur cinq capteurs',[
        f"L’évaluation hors pannes porte sur {e1['n_test']:,} lignes de test et cinq capteurs simulés. La méthode retenue sur validation est {e1['selection']}. Les nombres de ce tableau ne doivent pas être mélangés avec l’expérience initiale à quatre capteurs, conservée dans E1_calibration.json.",
        'La correction linéaire avec humidité réduit fortement la MAE par rapport à la mesure brute. XGBoost obtient ici une MAE de test légèrement inférieure, mais cette observation ne justifie pas de modifier a posteriori la règle de sélection. Le modèle choisi reste celui qui avait la plus faible MAE sur la validation, avant consultation du test.',
        'La correction EPA apporte aussi un gain face au brut dans ce simulateur, mais reste moins adaptée que les régressions apprises localement. Ce résultat est cohérent avec un décalage entre la formule instrumentale publiée et les erreurs artificielles injectées. Une comparaison instrumentale exigerait des données PurpleAir cf_1, les deux canaux, l’humidité propre à l’appareil et un protocole de qualité approprié.'
    ],table=[['Méthode','MAE','RMSE','R²'],*[[{'aucune':'Sans correction','lineaire_simple':'Régression simple','lineaire_humidite':'Régression + humidité','xgboost':'XGBoost','epa_barkjohn_2021_transfert':'EPA (transfert)'}[k],str(v['MAE']),str(v['RMSE']),str(v['R2'])] for k,v in e1['test_hors_pannes'].items()]],figure='figures/complet_E1.png')
    page('Fiabilité, exclusion et recalibration',[
        'La fiabilité est une fonction de l’erreur relative médiane des dernières heures face à la station voisine. Elle est comprise entre zéro et un. Une valeur bloquée sur six mesures brutes reçoit une fiabilité nulle. Un score faible ne déclenche pas aveuglément une correction : une panne, une dérive progressive et un effet météorologique commun appellent des décisions différentes.',
        'Le biais propre compare le capteur aux autres capteurs après prise en compte de leur biais commun. Une anomalie brutale ou une valeur bloquée conduit à l’exclusion et à une demande de maintenance. Une dérive stable, observée deux cycles consécutifs, peut déclencher une correction multiplicative si la fiabilité s’améliore suffisamment. Le facteur cumulé est borné pour éviter de masquer une panne durable.',
        'Les exclusions, corrections et soupçons sont mémorisés entre cycles. Une série exclue ne transmet plus de PM2.5 calibré au chemin de fusion. Si un capteur redevient cohérent, une réintégration est possible. Le Superviseur efface la mémoire des capteurs lors d’un retour dans le temps ou d’un saut supérieur à sept jours, car les décisions de l’ancien épisode ne sont plus applicables.'
    ],table=[['Observation','Décision'],['Valeur bloquée / biais extrême','Exclusion, maintenance'],['Dérive propre stable, répétée','Recalibration si amélioration vérifiée'],['Déviation commune des capteurs','Surveillance, pas de correction propre'],['Retour à un comportement normal','Réintégration possible'],['Sources bas coût inutilisables','Repli sur référence officielle']])
    page('Variables de prévision',[
        'Les modèles prédisent directement la cible à t+24 ou t+48 à partir d’informations connues à t. Les variables PM2.5 comprennent la concentration actuelle, les retards d’une, vingt-quatre et quarante-huit heures, ainsi que la moyenne et l’écart-type glissants sur vingt-quatre heures. Le décalage par ligne est autorisé seulement après vérification de la régularité horaire par station.',
        'Les variables météorologiques incluent température, humidité, point de rosée, pression, pluie et vitesse du vent. La direction du vent est représentée par sinus et cosinus pour conserver la proximité entre nord et nord-nord-ouest. Des composantes cycliques décrivent l’heure, le jour de semaine et le mois. Les coordonnées, la zone et l’identité de station décrivent le contexte spatial.',
        'Les indicateurs de qualité, les étiquettes peak et split et les mesures brutes ne font pas partie des variables autorisées. La vérification de l’inférence retire explicitement les lignes postérieures à l’heure du cycle. Le minimum de quarante-neuf heures complètes découle du retard de quarante-huit heures ; la fenêtre demandée par le système contient soixante-douze heures.'
    ],table=[['Famille','Exemples'],['Historique PM2.5','t, t−1, t−24, t−48, moyenne et dispersion 24 h'],['Météo','Température, humidité, pression, pluie, vent'],['Temps cyclique','Heure, jour de semaine, mois'],['Spatial','Station, latitude, longitude, zone'],['Interdit','split, peak, pm25_flag et vérité des pannes']])
    page('Découpage chronologique et purge',[
        'Un découpage aléatoire créerait des voisinages temporels entre apprentissage et test. Le projet sépare l’ajustement, la sélection des modèles, la calibration des intervalles et le test dans l’ordre du temps. Les cibles à quarante-huit heures sont purgées à chaque frontière : une origine située avant la frontière ne suffit pas si sa cible la traverse.',
        'L’ajustement se termine avant décembre 2015. Décembre 2015 et janvier 2016 servent à choisir le modèle pour chaque horizon. Février 2016 sert à calculer les quantiles des erreurs absolues des intervalles. Les origines de test commencent en mars 2016 et se terminent assez tôt pour que leurs cibles restent dans le test.',
        'Les modèles ne sont pas réentraînés après sélection. Ce choix préserve l’indépendance du mois de calibration des résidus. Les mêmes origines sont utilisées entre modèles et horizons. Le fichier de provenance enregistre les empreintes des données, les versions de bibliothèques, les variables et la règle de sélection. Un score final ne sert jamais à choisir un hyperparamètre ou à remplacer le modèle retenu.'
    ],table=[['Partition','Période / rôle','Origines'],['Ajustement','Jusqu’à novembre 2015','288 288'],['Sélection','Déc. 2015–janv. 2016','17 280'],['Intervalles','Février 2016','7 776'],['Test','Mars 2016–février 2017','104 544']])
    page('Persistance, XGBoost et Prophet',[
        'La persistance prévoit la dernière concentration connue. Elle fournit une référence simple à battre. XGBoost apprend des interactions non linéaires entre historique, météo et temps. Le réglage utilise des arbres de profondeur limitée, de la régularisation et un sous-échantillonnage ; les graines fixées permettent de reproduire l’apprentissage.',
        'Prophet est utilisé comme modèle direct par station et par horizon, avec une tendance plate et des composantes additives. Les régresseurs sont les observations disponibles à l’origine t et la cible d’apprentissage est PM2.5(t+h). Il ne reçoit pas la météo future réelle. Le projet entraîne vingt-quatre modèles Prophet pour la concentration horaire, puis un ensemble distinct pour la moyenne sur vingt-quatre heures.',
        'Un évaluateur exact accélère l’inférence du Prophet plat additif. Sa sortie est vérifiée contre Prophet.predict ; cette optimisation ne remplace pas le modèle par une approximation. Le choix du modèle dépend uniquement de la MAE sur sélection. Une meilleure MAE de test d’un candidat non retenu est rapportée sans changer ce choix. Le LSTM de la fiche est un bonus et n’est pas nécessaire à la comparaison obligatoire.'
    ],figure='figures/rahil_e2_comparaison.png')
    hourly_rows=[['Modèle','Horizon','MAE test','RMSE test','R² test']]
    for name,hs in e2['modeles'].items():
        for h,v in hs.items():hourly_rows.append([name,h,*[f"{v['test'][k]:.3f}" for k in ['MAE','RMSE','R2']]])
    page('E2 : prévision horaire',[
        'Prophet est retenu aux deux horizons selon la validation chronologique. À +24 h, il obtient une MAE de 51,67 µg/m³ et un R² d’environ 0,216 sur le test. À +48 h, la MAE atteint 58,30 et le R² environ 0,035. La faible variance expliquée à quarante-huit heures limite la précision des décisions à cette échéance.',
        'La comparaison à la persistance montre un gain, mais ne suffit pas à qualifier le système de performant pour chaque épisode. XGBoost obtient une MAE de test plus faible à vingt-quatre heures ; ce constat est présenté comme un diagnostic et ne provoque pas une sélection sur le test. Les scores par station et les erreurs individuelles permettent de repérer les difficultés locales.',
        'Sur les seules cibles réellement mesurées, Prophet obtient des MAE de 51,89 à +24 h et 58,53 à +48 h. Les résultats proches de ceux du test complet montrent que les estimations de complétion ne suffisent pas à expliquer le score global. Ils ne suppriment pas les autres sources d’incertitude ni le décalage possible vers une période récente.'
    ],table=hourly_rows)
    page('Incertitude et interprétation des modèles',[
        'Les intervalles sont calculés à partir d’un quantile des résidus absolus du mois de février 2016. Ils sont bornés à la plage opérationnelle des sorties. La couverture est mesurée sur le test et ne doit pas être présentée comme une garantie exacte sous toute distribution. L’autocorrélation et le changement de saison peuvent modifier la couverture réelle.',
        'Les couvertures de test sont d’environ 90,9 % à +24 h et 93,3 % à +48 h pour un niveau nominal de 90 %. Les intervalles restent larges. Une prévision centrale au-dessus d’un seuil ne signifie pas que le dépassement est certain ; la largeur de l’intervalle doit rester visible dans le tableau de bord et dans la discussion.',
        'SHAP explique XGBoost avec TreeExplainer et le Prophet retenu par une décomposition linéaire exacte de ses régresseurs et bases saisonnières. La somme base plus contributions est vérifiée contre la prédiction. Les variables historiques sont corrélées ; une contribution décrit une dépendance du modèle et non l’effet causal d’une intervention sur la pollution.'
    ],figure='figures/complet_SHAP_top8.png')
    rows=[['Modèle','Horizon','Précision','Rappel','F1']]
    for h,models in old3['horizons'].items():
        for n,s in models.items():rows.append([n,h,*[f"{s['horaire'][k]:.3f}" for k in ['precision','recall','F1']]])
    page('E3 : dépassement horaire au seuil de 75',[
        'Le contrat historique impose peak=1 quand la concentration horaire prévue dépasse strictement 75 µg/m³. Cette décision est conservée pour assurer la compatibilité des agents. Elle n’est pas une évaluation de la moyenne sur vingt-quatre heures et ne doit pas être présentée comme telle.',
        'La précision mesure la part des alertes prévues qui correspondent à un dépassement réel. Le rappel mesure la part des dépassements réels détectés. Leur moyenne harmonique F1 décrit un compromis, mais dépend du seuil et de la fréquence des événements. Les matrices de confusion et les faux négatifs sont conservés pour permettre une lecture indépendante.',
        'Prophet à +24 h présente ici un rappel supérieur à 0,71 et une précision proche de 0,51. Il détecte donc une partie importante des épisodes mais produit aussi des faux positifs. Les résultats à +48 h sont plus faibles. Une politique d’alerte réelle devrait expliciter le coût des deux types d’erreur et être validée avec les responsables concernés.'
    ],table=rows)
    rows=[['Modèle','Horizon','MAE moyenne24','F1 à 15']]
    for h,models in e3['horizons'].items():
        for n,s in models.items():rows.append([n,h,f"{s['test']['MAE']:.3f}",f"{s['test']['F1']:.4f}"])
    page('E3 : cible journalière et seuil de 15',[
        'Pour répondre au seuil de quinze mentionné dans la fiche, des modèles dédiés prédisent la moyenne des vingt-quatre heures se terminant à t+h. On ne transforme pas une prévision horaire isolée en moyenne journalière. Cette moyenne glissante constitue un diagnostic expérimental de dépassement ; elle n’est pas une certification réglementaire sur un calendrier de journées civiles.',
        'La comparaison reprend les mêmes partitions purgées. La persistance prévoit la moyenne glissante disponible à t. XGBoost et Prophet sont entraînés sur la cible moyenne24(t+h), puis comparés sans sélectionner sur le test. Les modèles journaliers sont enregistrés séparément des modèles horaires afin de ne pas confondre leurs unités de cible.',
        'La prévalence des dépassements est d’environ 88,5 % dans le test. Une règle annonçant toujours un dépassement obtient déjà un F1 proche de 0,939. Les F1 élevés des modèles doivent donc être comparés à cette référence : le gain est faible à +24 h et n’est pas établi à +48 h. Les erreurs de concentration restent utiles pour apprécier les différences que ce seuil bas discrimine mal.'
    ],table=rows,figure='figures/complet_E3_journalier.png')
    rows=[['Source','Horizon','Cible','MAE','F1']]
    for s,hs in e4['resultats'].items():
        for h,ts in hs.items():
            for t,v in ts.items():rows.append([s,h,'horaire75' if t=='horaire' else 'moyenne24 à 15',f"{v['MAE']:.3f}",f"{v['F1']:.4f}"])
    page('E4 : intérêt de la calibration pour prévoir',[
        f"L’ablation remplace la série PM2.5 de chacune des cinq stations voisines par le capteur brut ou calibré. Les variables historiques sont recalculées. La météo et les coordonnées officielles restent identiques. Les deux bras partagent {e4['origines_communes']:,} origines complètes ; les pertes courtes sont propagées au maximum trois heures, sans interpolation vers le futur.",
        'La calibration réduit la MAE horaire à +24 h de 55,99 à 52,54 µg/m³, et à +48 h de 59,73 à 59,04. Pour la moyenne sur vingt-quatre heures, elle réduit la MAE de 41,37 à 32,29 à +24 h, et de 50,42 à 48,84 à +48 h. L’effet dépend donc de la cible et de l’horizon.',
        'Le F1 horaire à +24 h baisse légèrement de 0,6105 à 0,6085 malgré le gain de MAE. La calibration n’améliore pas toutes les mesures simultanément. Le transfert reste expérimental : le modèle a été appris sur les stations et la vérité est celle de la station voisine, pas celle du point exact du capteur. Le chemin opérationnel ajoute des exclusions et un repli officiel qui ne sont pas confondus avec cette ablation.'
    ],table=rows)
    page('Architecture du système multi-agents',[
        'Le graphe LangGraph transporte un état partagé. Les agents utilisent des outils déterministes pour lire les fenêtres, calculer la fiabilité, inférer les modèles et vérifier les messages. Le comportement agentique apparaît dans les embranchements et les décisions tracées : re-collecte, exclusion, recalibration, retour vers un auteur, attente humaine ou repli.',
        'Le Collecteur élargit la période de lecture quand la proportion de trous dépasse 30 %, avec au maximum deux essais. Le Calibrateur évalue la fenêtre et met à jour sa mémoire. Le contrôle du Superviseur constate les sources utilisables. Le Prévisionniste produit les deux horizons, puis le Recommandeur et le Critique traitent le conseil à +24 h.',
        'Une prévision invalide peut être renvoyée au Prévisionniste. Un conseil rejeté peut être réécrit deux fois. Si les essais sont épuisés, le système diffuse seulement un message prudent fondé sur les mesures courantes, identifié comme repli. Le graphe ne publie pas un conseil de prévision non vérifié. La version historique reste disponible et les extensions sont regroupées dans le paquet projet31.'
    ],code='Collecteur -> Calibrateur -> Controle -> Previsionniste\n                                      -> Recommandeur -> Critique\nConseil rejete      : Critique -> Recommandeur (maximum 2 reecritures)\nPrevision invalide : Critique -> Previsionniste (maximum 1 nouvel essai)\nRisque tres eleve  : Validation humaine -> Publication ou Refus\nEssais epuises     : Repli prudent fonde sur les mesures')
    rows=[['Indicateur','Sans boucles','Avec boucles']]
    for key in ['cycles','erreur_capteurs_MAE','conseils_faux_publies','erreurs_conseil_injectees','valeurs_capteurs_tres_fausses','exclusions','recalibrations','reintegrations']:
        label={'cycles':'Cycles','erreur_capteurs_MAE':'MAE capteurs (µg/m³)','conseils_faux_publies':'Conseils faux publiés','erreurs_conseil_injectees':'Erreurs de conseil injectées','valeurs_capteurs_tres_fausses':'Mesures très fausses publiées','exclusions':'Exclusions','recalibrations':'Recalibrations','reintegrations':'Réintégrations'}[key]
        rows.append([label,*[str(e5['resultats'][arm][key]) for arm in ['sans_boucles','avec_boucles']]])
    page('E5 : effet des boucles sur une année',[
        'Les deux bras rejouent une année de test, avec un cycle toutes les six heures, soit 1 460 cycles par configuration. Les cinq capteurs simulés, la dérive injectée de +30 % sur Wanliu et les erreurs de conseil sont identiques. La graine de l’injection de conseil est fixée à un. La source de prévision calibrée est disponible dans les deux bras ; la différence est le contrôle des agents et leurs boucles.',
        'Le Recommandeur utilise un secours déterministe explicitement configuré pour cette ablation. Ce choix permet de reproduire les erreurs injectées et d’isoler la capacité du Critique à les empêcher d’atteindre la publication. Il ne mesure pas la fréquence spontanée d’erreur d’un LLM ni la qualité linguistique de ses conseils. Ces aspects sont testés séparément sur une exécution réelle.',
        'Les validations humaines de cette expérience automatisée sont des réponses positives simulées. L’interface et la reprise SQLite sont vérifiées séparément avec une décision explicite. Les durées enregistrées ont été mesurées sous charge concurrente : elles servent à tracer l’exécution, pas à comparer des architectures matérielles.'
    ],table=rows)
    page('Recommandeur et relecture LLM réelle',[
        'Le Recommandeur utilise Ollama localement avec qwen2.5:1.5b. Les niveaux de risque et les chiffres restent calculés par les outils ; le LLM rédige deux messages structurés, destinés au grand public et aux personnes sensibles. Le schéma JSON, la longueur et le vocabulaire sont contrôlés. Le modèle reçoit les raisons d’un rejet pour réécrire son message.',
        'Le Critique applique toujours les règles indépendantes : cohérence du niveau, chiffres issus des prévisions, intervalle plausible, présence des deux messages et absence de prescription. La version complète peut ajouter une relecture par un second appel local au LLM. Le verdict doit être un booléen JSON strict ; une chaîne de caractères comme "false" n’est pas acceptée comme un verdict.',
        'Un échec réseau ou un format invalide est signalé. Le Recommandeur peut utiliser un texte déterministe identifié comme secours ; le Critique conserve ses règles si la relecture locale est indisponible. La provenance affichée distingue ces cas. Aucun appel payant n’est activé pour les validations de la livraison.',
        'La preuve réelle enregistrée montre une erreur volontaire, un rejet, une réécriture issue du LLM puis une relecture locale du Critique. Un exemple réussi ne constitue pas une évaluation statistique complète des hallucinations. Les garanties du projet reposent d’abord sur les règles explicites et la possibilité de ne pas publier.'
    ],table=[['Contrôle réel','Résultat'],['Auteur du conseil',validation['llm_reel']['conseil']['auteur']],['Critique',str(validation['llm_reel']['critique']['valide'])],['Relecture',validation['llm_reel']['critique'].get('relecture_llm','')]])
    page('Mémoire SQLite et validation persistante',[
        'La base SQLite enregistre les cycles, les décisions ordonnées et la mémoire des agents. L’état est sérialisé en JSON, avec traitement explicite des tableaux et des dates. Les écritures d’un cycle et de sa mémoire sont transactionnelles. Le journal WAL permet de lire les données pendant une écriture. La base reste locale et est exclue du dépôt Git.',
        'Un profil sépare les démonstrations indépendantes. Au redémarrage, les exclusions, facteurs de correction, soupçons et dernière heure sont restaurés. Un cycle en attente conserve son brouillon sans conseil publié. Il peut être rechargé puis validé ou refusé explicitement. Une décision ne peut pas être appliquée deux fois à un cycle déjà traité.',
        'La pause est une suspension applicative de publication, persistée dans SQLite, et non un checkpoint natif LangGraph. La reprise ne relance pas automatiquement le Recommandeur et ne transforme pas une attente en approbation. Elle vérifie que le Critique avait accepté le conseil. La validation d’un ancien cycle ne doit pas écraser la mémoire du calibrateur d’un cycle plus récent.',
        'La preuve de redémarrage utilise un véritable épisode de risque très élevé, puis deux instances distinctes du système. Le statut reste en attente entre les instances et devient publié seulement après la décision explicite de la procédure de vérification.'
    ],table=[['Table','Rôle'],['cycles','Heure, profil, statut et état complet'],['decisions','Ordre, auteur, décision et justification'],['memoire_agents','Exclusions, corrections, soupçons et dernière heure']])
    page('Interface et démonstration',[
        'L’interface Streamlit présente d’abord la carte du réseau, les paramètres du cycle et les scores historiques. Le menu choisit un scénario, une date et une heure de Pékin. Le mode de robustesse regroupe les injections d’erreur, la dérive, les cycles successifs, la source de prévision et la relecture LLM supplémentaire.',
        'Après exécution, les onglets montrent la carte, les prévisions avec intervalles, les décisions, le parcours des agents, la calibration, l’évaluation et SHAP. Les conseils en attente sont distincts des conseils publiés. Le bouton de reprise recharge une analyse persistée du profil. L’export UTC fournit un contrat compatible avec la fiche tout en conservant l’export historique.',
        'Une présentation sobre privilégie les unités, la date des données et la provenance. Le mode Collecte actuelle montre les observations OpenAQ disponibles et la météo de modèle. Il n’affiche pas de prévision historique déguisée en prévision actuelle. La démonstration de secours doit montrer au moins un rejet et une attente humaine, en indiquant que les observations sont rejouées.'
    ],figure='.audit/interface_20261202/accueil.png')
    page('Collecte OpenAQ et météo externe',[
        'Le connecteur OpenAQ v3 utilise une clé personnelle placée dans .env et transmise dans un en-tête HTTPS. La recherche de stations conserve les identifiants de la source. La lecture des moyennes horaires parcourt les pages et contrôle le paramètre PM2.5 et l’unité µg/m³. Un indice AQI ne peut pas remplacer une concentration sans conversion validée.',
        'Les dates sont normalisées en UTC. Les observations horaires d’OpenAQ décrivent la fin d’un intervalle : cette convention est conservée. Les mesures négatives, non finies ou hors de la période demandée ne sont pas ingérées. Les erreurs d’authentification et de quota sont explicites. Les mesures enregistrées localement sont dédupliquées par source, capteur et heure.',
        'La collecte météo Open-Meteo a été exécutée réellement. Le fichier reçu contient les heures passées disponibles dans la réponse ; les heures futures ne sont pas présentées comme observations actuelles. La nature est affichée : sorties de modèles météorologiques ou réanalyse, pas mesure instrumentale locale. Leur usage dans un modèle opérationnel exigerait aussi un contrôle de la date d’émission.',
        'Aucune clé OpenAQ personnelle n’était disponible pendant la finalisation. Les tests du client utilisent des réponses contrôlées ; ils ne constituent pas une collecte authentifiée de stations actuelles. Il reste à configurer la clé, vérifier les instruments et licences, puis démontrer la couverture commune et la correspondance avec les stations du modèle. Les prévisions sur données actuelles restent désactivées.'
    ],code='python collecter_donnees.py --meteo\npython collecter_donnees.py --stations\npython collecter_donnees.py --capteur ID_CAPTEUR\n# Bornes explicites : --debut 2026-11-01T00:00:00Z --fin ...\n# OPENAQ_API_KEY dans .env ; jamais dans les URLs ou dans Git')
    page('Contrats, installation et reproductibilité',[
        'Le contrat interne historique utilise les heures locales de Pékin et les colonnes du système initial. Le nouveau contrat exporté utilise UTC et des noms explicites : timestamp, sensor_id, horizon, prevision, valeur_basse, valeur_haute, pic et cible_utc. La conversion change le fuseau, pas l’instant. Le fichier data/sample.csv donne une semaine de mesures dans le format d’échange.',
        'L’environnement validé utilise Python 3.13.5 avec des dépendances figées ; la fiche proposait Python 3.11. Une exécution sous 3.11 ne doit donc pas être annoncée comme vérifiée sans test. Le dépôt fournit les scripts, modèles et données de démonstration autorisées. Les secrets, bases locales, outils installés et environnements virtuels sont exclus.',
        'Les tests vérifient la causalité, les partitions, les contrats, la parité Prophet, les conseils, les boucles, la sérialisation SQLite, la reprise humaine, les unités API et le comportement de l’interface. Les validations réelles du LLM et de la météo restent distinctes des tests à réponses simulées. Les résultats XML et les empreintes des artefacts permettent de retracer la livraison.'
    ],code='python -m venv .venv\n.venv\\Scripts\\python -m pip install -r requirements-lock.txt\n.venv\\Scripts\\python -m streamlit run app.py\n\npython lancer_systeme.py --heure "2016-04-10 12:00"\npython lancer_systeme.py --source calibre --critique-llm\npython -m pytest -q')
    page('Limites et conclusion',[
        'AirSentinel démontre un système de décision reproductible sur des données historiques et des défauts simulés. La correction causale supprime l’utilisation du futur dans le nettoyage, au prix d’une estimation moins précise des trous courts. Les modèles surpassent la persistance en erreur de concentration, mais la prévision horaire à quarante-huit heures explique peu de variance et les intervalles sont larges.',
        'Les cinq capteurs sont simulés à proximité de stations connues. Les biais du simulateur favorisent certaines méthodes et ne reproduisent pas toute la complexité instrumentale. La formule EPA est appliquée hors de son contexte matériel vérifié. Le transfert des capteurs calibrés vers les modèles officiels reste une expérience sur stations voisines et non une validation de mesures au point exact du capteur.',
        'Le seuil journalier de quinze est fréquemment dépassé à Pékin. Un F1 proche de 0,94 peut être obtenu par une règle triviale annonçant toujours un dépassement. Les résultats ne justifient donc pas de présenter ce seul nombre comme une forte capacité de détection. La calibration améliore la MAE dans E4 mais pas tous les F1.',
        'Les boucles montrent leur intérêt sur les scénarios injectés : elles empêchent une partie des mauvaises données ou conseils d’atteindre la publication. SQLite ajoute la traçabilité et une vraie reprise applicative de l’attente humaine. La suite du travail de terrain consiste à authentifier la collecte OpenAQ, réunir un réseau réel suffisamment documenté et valider de nouveaux modèles sur des observations récentes avant toute utilisation opérationnelle.'
    ])
    page('Références et preuves de livraison',[
        'UCI Machine Learning Repository. Beijing Multi-Site Air Quality. Dataset 501 ; DOI 10.24432/C5RK5G. Source des observations historiques et description des variables. https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data',
        'Barkjohn, K. K., Gantt, B. et Clements, A. L. (2021). Development and application of a United States-wide correction for PM2.5 data collected with the PurpleAir sensor. Atmospheric Measurement Techniques, 14, 4617–4637. https://amt.copernicus.org/articles/14/4617/2021/',
        'Organisation mondiale de la Santé (2021). WHO global air quality guidelines. Le niveau de quinze est défini pour une moyenne sur vingt-quatre heures ; son usage ici est un diagnostic de dépassement glissant. https://www.who.int/publications/i/item/9789240034228',
        'OpenAQ. Documentation API v3, ressources Measurements et Dates, times and timezones. https://docs.openaq.org/resources/measurements ; https://docs.openaq.org/using-the-api/dates-datetimes',
        'Open-Meteo. Documentation des API météo et météo historique. https://open-meteo.com/en/docs ; https://open-meteo.com/en/docs/historical-weather-api',
        'Pièces vérifiables : resultats/E1_complet.json, E2_prevision.json, E3_seuil15_journalier.json, E4_complet.json, E5_complet.json ; validation_systeme_complet.json ; tests_finaux.xml ; audit_nettoyage_causal.json ; models/ ; notebooks/01 à 05 ; data/sample.csv.',
        'Les documents techniques antérieurs restent joints pour l’audit du nettoyage et l’historique des résultats. Le présent rapport commun précise le périmètre de la version AirSentinel et les limites qui restent à lever avec des données réelles.'
    ])
    assert len(pages)==30,len(pages)
    fonts=Path('C:/Windows/Fonts')
    pdfmetrics.registerFont(TTFont('AF',str(fonts/'arial.ttf')))
    pdfmetrics.registerFont(TTFont('AFB',str(fonts/'arialbd.ttf')))
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='BodyAF',fontName='AF',fontSize=11.5,leading=18,spaceAfter=12,textColor=colors.HexColor('#263B49')))
    styles.add(ParagraphStyle(name='TitleAF',fontName='AFB',fontSize=21,leading=27,spaceAfter=20,textColor=colors.HexColor('#17374A')))
    styles.add(ParagraphStyle(name='CellAF',fontName='AF',fontSize=9.1,leading=12))
    story=[];md=['# AirSentinel — Rapport final commun']
    for i,p in enumerate(pages):
        start_index=len(story)
        title=f"{i+1:02d} · {p['title']}"
        story.append(Paragraph(escape(title),styles['TitleAF']));md.extend(['',f'## {title}',''])
        for body in p['body']:
            story.append(Paragraph(escape(body),styles['BodyAF']));md.extend([body,''])
        if p['table']:
            rows=[[Paragraph(escape(str(v)),styles['CellAF']) for v in row] for row in p['table']]
            table=Table(rows,colWidths=[499/len(rows[0])]*len(rows[0]),repeatRows=1)
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E6EEF1')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#087F8C')),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
            story.extend([table,Spacer(1,12)])
            md.extend(['| '+' | '.join(map(str,p['table'][0]))+' |','|'+'---|'*len(p['table'][0]),*['| '+' | '.join(map(str,row))+' |' for row in p['table'][1:]],''])
        if p['code']:
            story.append(Preformatted(p['code'],ParagraphStyle(name='CodeAF',fontName='Courier',fontSize=8.1,leading=12,textColor=colors.HexColor('#17374A'))))
            md.extend(['```text',p['code'],'```',''])
        if p['figure'] and (ROOT/p['figure']).exists():
            with PILImage.open(ROOT/p['figure']) as im:w,h=im.size
            used=sum(item.wrap(499,2000)[1]+getattr(item,'getSpaceBefore',lambda:0)()+getattr(item,'getSpaceAfter',lambda:0)() for item in story[start_index:])
            height=min(300,499*h/w,735-used);width=height*w/h
            assert height>=90,(i+1,height)
            story.append(Image(str(ROOT/p['figure']),width=width,height=height))
            md.extend([f"![{p['title']}]({p['figure']})",''])
        if i<len(pages)-1:story.append(PageBreak())
    out=ROOT/'output/pdf/Rapport_Final_AirSentinel.pdf'
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#DCE5E9'));canvas.line(48,40,547,40)
        canvas.setFont('AF',8);canvas.setFillColor(colors.HexColor('#617685'))
        canvas.drawString(48,26,'AirSentinel · Projet 31 · Expériences historiques et capteurs simulés')
        canvas.drawRightString(547,26,str(doc.page))
    doc=SimpleDocTemplate(str(out),pagesize=(595.28,841.89),leftMargin=48,rightMargin=48,topMargin=45,bottomMargin=54,
        title='AirSentinel — Rapport final',author='Rahil Msouhli et Zineb')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    (ROOT/'docs').mkdir(exist_ok=True)
    (ROOT/'docs/RAPPORT_FINAL_AIRSENTINEL.md').write_text('\n'.join(md),encoding='utf-8')
    print(out)


if __name__=='__main__':build()
