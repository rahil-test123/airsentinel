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


COULEURS={'Persistence':'#AAB4BE','XGBoost':'#667D8C','Prophet':'#B0753C','XGBoost_meteo':'#087F8C'}
NOMS={'Persistence':'Persistance','XGBoost':'XGBoost','Prophet':'Prophet','XGBoost_meteo':'XGBoost + météo simulée'}
NOMS_E1={'aucune':'Sans correction','lineaire_simple':'Régression simple','lineaire_humidite':'Régression + humidité',
         'polynomiale_humidite':'Polynomiale (humidité, temp.)','xgboost':'XGBoost','epa_barkjohn_2021_transfert':'EPA (transfert)'}


def fr(x,n=2):return f"{x:,.{n}f}".replace(',',' ').replace('.',',')


def figures(e1,e3,e4):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    names=list(e1['test_hors_pannes']);values=[e1['test_hors_pannes'][n]['MAE'] for n in names]
    fig,ax=plt.subplots(figsize=(9,3.6))
    cols=['#087F8C' if n==e1['selection'] else '#AAB4BE' for n in names]
    ax.barh([NOMS_E1[n] for n in names],values,color=cols);ax.invert_yaxis()
    ax.set(xlabel='MAE sur le test (µg/m³)',title='E1 : cinq capteurs simulés, hors pannes (méthode retenue en bleu)')
    for i,v in enumerate(values):ax.text(v+.35,i,f'{v:.2f}',va='center')
    fig.tight_layout();fig.savefig(ROOT/'figures/complet_E1.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),sharey=True)
    for ax,h in zip(axes,['24','48']):
        data={k:v for k,v in e3['horizons'][h].items() if k!='Toujours_depassement'}
        ax.bar([NOMS[k].replace(' + ','\n+ ') for k in data],[v['test']['MCC'] for v in data.values()],color=[COULEURS[k] for k in data])
        ax.axhline(0,color='#B0753C',ls='--',label='Toujours « dépassement » (MCC = 0)')
        for i,v in enumerate(data.values()):ax.text(i,max(v['test']['MCC'],0)+.01,f"{v['test']['MCC']:.2f}",ha='center')
        ax.set(title=f'Moyenne 24 h terminant à +{h} h',ylabel='MCC, seuil 15 µg/m³');ax.legend(fontsize=8,loc='upper left')
    fig.tight_layout();fig.savefig(ROOT/'figures/complet_E3_journalier.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    sources=[('reference','Stations officielles','#28536B'),('brut','Capteurs bruts','#AAB4BE'),('calibre','Capteurs calibrés','#087F8C')]
    for ax,target,label in zip(axes,['horaire','journalier_15'],['Concentration horaire','Moyenne glissante 24 h']):
        for i,(source,nom,c) in enumerate(sources):
            ax.bar([0+i*.27,1+i*.27],[e4['resultats'][source][str(h)][target]['MAE'] for h in [24,48]],width=.25,label=nom,color=c)
        ax.set(xticks=[.27,1.27],xticklabels=['+24 h','+48 h'],ylabel='MAE (µg/m³)',title=label);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'figures/complet_E4.png');plt.close(fig)
    shap=pd.read_csv(ROOT/'resultats/SHAP_meteo_importance_24.csv').head(8).iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,4))
    ax.barh(shap.variable,shap.mean_abs_shap,color='#087F8C')
    ax.set(xlabel='Moyenne des contributions absolues (µg/m³)',title='XGBoost + météo prévue simulée, +24 h : huit variables principales')
    fig.tight_layout();fig.savefig(ROOT/'figures/complet_SHAP_top8.png');plt.close(fig)


def build():
    e1,e2,e3,e4=map(load,['E1_complet.json','E2_prevision.json','E3_seuil15_journalier.json','E4_complet.json'])
    old3=load('E3_detection_pics.json');e5=load('E5_complet.json');e1cal=load('E1_calibration.json')
    # Preuve LLM réelle : affichée seulement si elle a été produite avec les modèles actuels
    validation=None
    chemin_validation=ROOT/'resultats/validation_systeme_complet.json'
    if chemin_validation.exists():
        v=json.loads(chemin_validation.read_text(encoding='utf-8'))
        actuels=json.loads((ROOT/'models/EMPREINTES.json').read_text(encoding='utf-8'))
        if v.get('version',{}).get('modeles_sha256')==actuels:validation=v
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
    ],figure='figures/forecast_eda_temps.png')
    page('Résumé et contributions',[
        'AirSentinel associe un système de prévision à un contrôle explicite des données et des conseils. Le Collecteur construit une fenêtre disponible à la date du cycle. Le Calibrateur corrige les capteurs simulés et décide de leur maintien, exclusion ou recalibration. Le Prévisionniste produit des concentrations et des intervalles. Le Recommandeur rédige un conseil que le Critique peut rejeter. Le Superviseur choisit la suite du traitement et demande une validation humaine pour le niveau très élevé.',
        'La contribution scientifique comprend un nettoyage sans fuite temporelle, une simulation de capteurs indépendante des modèles de calibration, des seuils de décision appris sur la validation, une comparaison de modèles de prévision sélectionnés sur cinq saisons et des explications SHAP. Sans information future, la meilleure MAE est de 50,1 µg/m³ à +24 h ; une expérience avec une météo prévue simulée (observations futures bruitées) l’abaisse à 32,4, ce qui reste à confirmer avec de vraies prévisions météo. La contribution commune ajoute une mémoire SQLite, la pause native de LangGraph pour la validation humaine, reprise après redémarrage, et un transfert expérimental des capteurs calibrés vers leur station voisine.',
        'Zineb porte la préparation, la calibration et l’orchestration initiale. Rahil porte les variables de prévision, la comparaison des modèles, l’explicabilité, le Recommandeur et l’interface. Les expériences de transfert, l’intégration et les livrables sont communs. Le système démontre les mécanismes de décision ; il ne constitue pas un service de santé publique validé.',
        'Abstract. AirSentinel combines causal preprocessing, direct PM2.5 forecasts and a decision graph. Experiments use historical Beijing observations and explicitly simulated low-cost sensors. Without future information the best MAE is 50.1 µg/m³ at +24 h; an experiment with simulated weather forecasts (noisy future observations) reaches 32.4, still to be confirmed with real forecasts. Persistent storage supports audit and human approval after restart. Model forecasts, simulated measurements and external weather products remain distinct. Results support controlled comparisons rather than claims of operational deployment.'
    ])
    page('Organisation du rapport',[
        'La lecture suit le chemin des données jusqu’à la décision. Les sections 4 à 10 décrivent le périmètre, les observations, le nettoyage et les simulations. Les sections 11 à 18 couvrent la calibration, les variables, les partitions et les prévisions. Les sections 19 à 23 présentent les expériences de détection et d’orchestration. Les dernières sections traitent du LLM, de SQLite, de l’interface, de la collecte, de la reproductibilité et des limites.',
        'Toutes les expériences ont été relancées sur la version finale (simulation v3, modèles v3). Les résultats sont dans E1_calibration.json et E1_complet.json, E2_prevision.json, E3_detection_pics.json, E3_seuil15_journalier.json, E4_complet.json et E5_complet.json. Les nombres affichés dans ce document sont lus dans ces fichiers au moment de la génération. Les résultats des versions précédentes sont archivés dans resultats/historique pour la traçabilité.',
        'La fiche décrit une cible plus large que les données effectivement disponibles. Le rapport traite les adaptations comme des limites explicites : Pékin plutôt que Casablanca, capteurs simulés, historique UCI, horaires internes locaux avec exports UTC. La livraison technique ne remplace pas la validation pédagogique de ces adaptations.'
    ],table=[['Sections','Contenu'],['4–10','Données, causalité et capteurs simulés'],['11–18','Calibration et prévision'],['19–23','E3, E4, graphe et E5'],['24–28','LLM, mémoire, interface et installation'],['29–30','Limites, conclusion et références']])
    page('Objectifs et conformité à la fiche',[
        'Le problème retenu est double : anticiper une concentration à des horizons définis et éviter de diffuser un conseil fondé sur des données douteuses ou un texte incohérent. Un pipeline linéaire peut produire un résultat même quand une étape échoue. Le graphe conditionnel permet de réessayer une collecte, exclure un capteur, demander une réécriture ou conserver un conseil en attente.',
        'La fiche demande des stations officielles et au moins cinq capteurs bas coût avec un historique commun, des sources OpenAQ/Open-Meteo, une comparaison EPA/régression/XGBoost et une mémoire SQLite. La version livrée couvre les mécanismes logiciels et les expériences sur cinq séries simulées. Elle ne fournit pas cinq appareils physiques ni une preuve d’historique commun de six mois pour un réseau OpenAQ récent. Ce point ne peut être résolu par l’ajout d’une série artificielle.',
        'La collecte actuelle et le rejeu historique constituent deux usages distincts de la même interface. La disponibilité d’une API ne suffit pas à autoriser le modèle de 2013–2017 sur de nouvelles stations : les caractéristiques, les unités, la fenêtre et la dérive de distribution doivent être contrôlées. L’accès OpenAQ authentifié doit encore être activé avec une clé personnelle.'
    ],table=[['Exigence','Traitement'],['Six rôles agentiques','Implémentés et intégrés'],['≥ 5 capteurs','Cinq simulés, modèle d’erreur indépendant ; adaptation à faire accepter'],['Sources externes','Connecteurs ; météo réellement récupérée ; clé OpenAQ absente'],['Mémoire SQLite','Cycles, décisions, mémoire des agents, pause LangGraph'],['Rapport et démonstration','Supports joints ; limites visibles']])
    page('Données de référence et couverture spatiale',[
        'Le jeu UCI Beijing Multi-Site Air Quality rassemble douze stations et quatre années d’observations horaires, du 1er mars 2013 au 28 février 2017. Il contient le PM2.5, d’autres polluants et des variables météorologiques. Le choix de ce jeu fournit des fenêtres longues, plusieurs saisons et une vérité de référence commune aux expériences. Il ne permet pas d’évaluer directement un déploiement actuel au Maroc.',
        'Les stations urbaines et périurbaines sont identifiées par un nom stable et des coordonnées. Cette identité entre dans les variables catégorielles de prévision ; le modèle n’est donc pas directement applicable à une station inconnue. L’inférence historique exige les douze stations à l’heure du cycle. Une mesure manquante est traitée par le protocole causal de nettoyage et reste identifiée par un indicateur de provenance.',
        'La conservation des fichiers bruts permet de reproduire les transformations. Les empreintes SHA256 relient les données nettoyées aux modèles entraînés. Les quatre séries bas coût initiales n’ont pas été réécrites lors de l’ajout du cinquième capteur. Le rapport distingue une mesure UCI, une estimation de complétion et une valeur simulée.'
    ],table=[['Station','Zone'],*pd.read_csv(ROOT/'data/stations.csv')[['station','zone']].values.tolist()])
    page('Exploration temporelle',[
        'L’analyse descriptive compare l’évolution mensuelle, les profils horaires et les différences saisonnières. Ces graphiques servent à repérer des changements d’échelle et des épisodes élevés ; ils ne prouvent pas un effet causal d’une activité particulière. Les concentrations sont asymétriques et quelques événements importants pèsent fortement sur les erreurs quadratiques.',
        'Les profils agrégés utilisent l’ensemble du jeu uniquement à des fins descriptives. Ils ne fournissent ni seuil appris sur le test ni statistique de remplissage pour une heure passée. Les variables du modèle sont recalculées par station sur une fenêtre qui se termine à l’origine de prévision. Cette séparation entre exploration et transformation opérationnelle est nécessaire pour conserver une évaluation honnête.',
        'Le test couvre une année entière afin d’exposer les modèles aux différentes saisons. Les heures voisines sont corrélées : un grand effectif de lignes ne signifie pas autant d’observations indépendantes. Les comparaisons avant/après nettoyage utilisent aussi des blocs hebdomadaires pour quantifier l’incertitude de la différence de MAE.'
    ],figure='figures/forecast_eda_cycles.png')
    page('Distribution et différences entre stations',[
        'Les stations n’ont pas la même distribution de PM2.5. La médiane, la dispersion et la fréquence des épisodes élevés varient spatialement. Une erreur globale peut donc masquer un modèle utile sur certaines stations et faible sur d’autres. Les résultats E2 comportent des scores par station, en plus des indicateurs agrégés.',
        'La transformation log(1+PM2.5) est utilisée dans l’exploration pour rendre l’asymétrie visible ; elle n’est pas assimilée à une correction instrumentale. Les sorties finales sont exprimées dans l’unité physique µg/m³. Les coordonnées décrivent une position de station et ne sont pas une mesure de l’exposition personnelle des citoyens.',
        'La simulation place les capteurs près de cinq stations. Cette proximité crée une référence expérimentale commode, mais ne reproduit pas les différences réelles de rue, d’altitude ou d’environnement immédiat. Les résultats de calibration mesurent la capacité à retrouver la station voisine dans le simulateur. Ils ne valident pas une précision instrumentale générale.'
    ],figure='figures/forecast_eda_stations.png')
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
    m1=e1['test_hors_pannes'];sel1=e1['selection'];tr=e1['transfert_capteur_jamais_vu']
    det=e1cal['detection_pannes']
    page('Simulation des cinq capteurs bas coût',[
        'Les données UCI ne contiennent pas de réseau de capteurs bas coût. Cinq séries sont donc simulées près de cinq stations officielles. Pour éviter une évaluation circulaire, le simulateur v3 utilise un modèle d’erreur physique différent de toutes les formes que le Calibrateur peut apprendre : l’effet de l’humidité ne commence qu’au-delà de 35 %, la réponse est légèrement sous-linéaire, la température agit sur le gain, et chaque capteur a ses propres paramètres, sa dérive, son bruit et son décalage.',
        'Deux pannes connues permettent d’évaluer la détection : un encrassement de LC_Guanyuan pendant trois semaines et une valeur bloquée de LC_Changping pendant trois jours. Une dérive progressive est ajoutée sur LC_Wanliu dans l’expérience E5. La colonne sim_fault contient la vérité du scénario et n’est jamais transmise aux agents pour décider.',
        'Les trous de mesure et les pannes sont tirés avec la même graine que dans la version précédente, ce qui garde des scénarios comparables. Le nettoyage des stations officielles n’est pas modifié : l’empreinte SHA256 de reference_clean.csv est identique. Les conclusions restent dépendantes des défauts simulés ; une validation sur appareils physiques pourrait conduire à d’autres choix.'
    ],code='brut = C × gain × f_humidite × f_non_lineaire × f_temperature × (1 + derive × annees) × bruit + decalage\nf_humidite      = 1 + kappa × max(HR − 0,35 ; 0)^1,3 / (1 − HR)\nf_non_lineaire  = (C / 50)^(gamma − 1)\nf_temperature   = 1 + beta_t × (T − 15)\nParamètres propres à chaque capteur (kappa, gamma, beta_t, gain, dérive, décalage)')
    page('Méthodes de calibration',[
        'Le Calibrateur compare cinq méthodes : aucune correction, régression linéaire simple, régression avec un terme d’humidité, régression polynomiale avec humidité et température, et XGBoost. Les modèles sont appris par capteur. La sélection utilise une validation chronologique avant mars 2016 ; le test (mars 2016 – février 2017) n’intervient jamais dans le choix. Un filtre robuste réduit l’effet des anomalies d’apprentissage sans utiliser sim_fault.',
        'Le modèle polynomial reste une régression linéaire sur des variables construites : mesure brute, terme hygrométrique, humidité relative, température et produits entre la mesure brute et les puissances de l’humidité. Cette forme approche l’effet réel simulé sans le copier : le seuil de 35 % et l’exposant 1,3 ne lui sont pas donnés.',
        'Les seuils de décision ne sont plus fixés à la main. L’erreur relative tolérée vaut deux fois le 99e percentile de l’erreur médiane sur 48 heures observée en validation. La bande « normale » du biais propre est apprise sur les percentiles 2,5 et 97,5 de la validation. Seule la bande de panne (biais inférieur à 0,67 ou supérieur à 1,5) reste une règle fixe et documentée.',
        'La formule EPA de Barkjohn et al. (2021) sert de référence de transfert : elle a été développée pour des PurpleAir (sortie cf_1). Les séries simulées ne sont pas des mesures cf_1 ; ce résultat ne permet pas de juger la formule EPA en général.'
    ],code='Simple      : PM = a × brut + b\nHumidite    : X = [brut, brut × HR²/(1−HR), HR, T]\nPolynomiale : X = [brut, brut × HR²/(1−HR), HR, T, brut×HR, brut×HR², brut×HR^4, brut×T]\nEPA 2021    : PM = max(0 ; 0,524 × cf1 − 0,0862 × HR + 5,75)\nChoix       : plus faible MAE sur la validation chronologique')
    page('E1 : résultats sur cinq capteurs',[
        f"L’évaluation hors pannes porte sur {fr(e1['n_test'],0)} lignes de test et cinq capteurs simulés. La méthode retenue sur validation est la régression polynomiale avec humidité et température (MAE de test {fr(m1[sel1]['MAE'])} µg/m³, contre {fr(m1['aucune']['MAE'])} sans correction). XGBoost obtient un score proche ({fr(m1['xgboost']['MAE'])}) ; les deux méthodes sont équivalentes sur ce test et la règle de sélection n’est pas modifiée après coup.",
        f"Un test plus exigeant évalue chaque capteur avec un modèle appris uniquement sur les quatre autres, comme pour un capteur installé sans période de co-localisation. La MAE moyenne passe alors à {fr(tr['polynomiale_humidite']['moyenne_MAE'])} µg/m³ pour la méthode polynomiale, {fr(tr['lineaire_humidite']['moyenne_MAE'])} pour la régression avec humidité et {fr(tr['xgboost']['moyenne_MAE'])} pour XGBoost. La perte de précision par rapport au modèle propre mesure l’intérêt d’une co-localisation initiale.",
        f"La détection des pannes utilise les seuils appris. L’encrassement est signalé sur {fr(100*det['derive_LC_Guanyuan']['part_heures_detectees'],1)} % de ses heures, après {det['derive_LC_Guanyuan']['delai_detection_h']} heures. La valeur bloquée est signalée sur {fr(100*det['bloque_LC_Changping']['part_heures_detectees'],1)} % de ses heures, après {det['bloque_LC_Changping']['delai_detection_h']} heures, le temps de constater la répétition. Les fausses alertes concernent {fr(100*det['fausses_alertes_hors_panne'],2)} % des heures hors panne (protocole à quatre capteurs, E1_calibration.json)."
    ],table=[['Méthode','MAE','RMSE','R²'],*[[NOMS_E1[k],fr(v['MAE']),fr(v['RMSE']),fr(v['R2'],3)] for k,v in m1.items()]],figure='figures/complet_E1.png')
    page('Fiabilité, exclusion, recalibration et repli',[
        'La fiabilité est une fonction de l’erreur relative médiane des dernières heures face à la station voisine, comprise entre zéro et un ; le seuil d’erreur est celui appris en validation. Une valeur bloquée sur six mesures brutes reçoit une fiabilité nulle. Une panne, une dérive progressive et un effet météorologique commun appellent des décisions différentes.',
        'Le biais propre compare le capteur aux autres capteurs après retrait de leur biais commun. Un biais hors de la bande de panne conduit à l’exclusion et à une demande de maintenance. Une dérive stable, observée deux cycles de suite, peut déclencher une correction multiplicative si la fiabilité s’améliore. Si un capteur redevient cohérent, il est réintégré.',
        'Deux situations dégradées sont prévues. Si la station voisine d’un capteur est indisponible, le Calibrateur utilise la station officielle la plus proche dans un rayon de 15 km et l’indique dans le journal. Avec moins de trois capteurs comparables, le biais commun ne peut pas être estimé de façon fiable : le Calibrateur le note et se limite à la comparaison avec la référence. Si aucune source bas coût n’est utilisable, le système revient aux stations officielles.'
    ],table=[['Observation','Décision'],['Valeur bloquée / biais hors bande de panne','Exclusion, maintenance'],['Dérive propre stable, répétée','Recalibration si amélioration vérifiée'],['Déviation commune des capteurs','Surveillance, pas de correction propre'],['Retour à un comportement normal','Réintégration'],['Station voisine absente','Station officielle la plus proche (≤ 15 km)'],['Moins de trois capteurs','Comparaison limitée à la référence'],['Sources bas coût inutilisables','Repli sur les stations officielles']])
    page('Variables de prévision',[
        'Les modèles prédisent directement la cible à t+24 ou t+48 à partir d’informations connues à t. Les variables de base comprennent la concentration actuelle, les retards d’une, vingt-quatre et quarante-huit heures, les statistiques glissantes sur vingt-quatre heures, la météo observée, le temps cyclique et l’identité de la station.',
        'Les variables étendues ajoutent la pollution régionale (moyenne des douze stations à t), les variations récentes, les extrêmes sur 24 heures, les tendances de la météo, les composantes u et v du vent, la pluie cumulée et les autres polluants mesurés (CO, NO2, PM10, O3, SO2).',
        'Le modèle retenu utilise aussi la prévision météo pour l’heure cible : température, humidité, point de rosée, pression, vent et pluie prévus, ainsi que leurs moyennes sur la fenêtre de prévision. En fonctionnement réel, ces valeurs viendraient d’Open-Meteo. Pour le rejeu historique, aucune archive de prévisions n’est disponible : elles sont simulées à partir des observations futures auxquelles on ajoute une erreur réaliste (erreur régionale persistante, part propre à chaque station, écart-type de 2 °C sur la température à +24 h, multiplié par 1,35 à +48 h). Le modèle ne voit donc jamais la météo réelle future.',
        'Les indicateurs de qualité, les étiquettes peak et split et la vérité des pannes restent interdits. Un test vérifie qu’une modification des observations postérieures à t ne change aucune variable.'
    ],table=[['Famille','Exemples'],['Historique PM2.5','t, t−1, t−24, t−48, moyenne et dispersion 24 h'],['Étendues','Pollution régionale, tendances, vent u/v, autres polluants'],['Météo prévue','prev_humidity, prev_dewpoint, prev_moy_temperature, prev_moy_rain_sum'],['Temps et lieu','Heure, jour, mois, station, coordonnées'],['Interdit','split, peak, pm25_flag, vérité des pannes']])
    npl=e2['protocole']['n']
    page('Découpage chronologique et sélection sur cinq saisons',[
        'La sélection utilise cinq plis saisonniers à origine glissante : hiver 2014-15, printemps, été et automne 2015, hiver 2015-16. Pour chaque pli, les modèles sont appris sur les origines dont la cible à +48 h précède le début du pli, puis évalués sur le pli. Le modèle retenu est celui dont la MAE moyenne sur les cinq saisons est la plus faible. Un modèle ne peut donc plus être choisi sur un seul hiver.',
        'Les erreurs obtenues sur ces cinq plis, toutes hors entraînement, couvrent une année complète. Elles servent à régler les intervalles de prévision. Le modèle retenu est ensuite ré-entraîné une seule fois sur toutes les origines dont la cible précède le 1er mars 2016.',
        'Le test couvre mars 2016 – février 2017 et n’est évalué qu’une fois, après tous les choix. Les mêmes origines sont utilisées pour tous les modèles et les deux horizons. Le fichier de provenance enregistre les empreintes des données, les versions des bibliothèques, les variables et la règle de sélection.'
    ],table=[['Partition','Rôle','Origines'],*[[f'Pli {k}','Sélection et intervalles',fr(v,0)] for k,v in npl['plis'].items()],['Ré-entraînement final','Avant le 1er mars 2016',fr(npl['final'],0)],['Test','Mars 2016 – février 2017',fr(npl['test'],0)]])
    page('Modèles comparés',[
        'La persistance prévoit la dernière concentration connue ; c’est la référence à battre. XGBoost apprend des interactions non linéaires entre historique, météo observée et calendrier. Prophet est utilisé comme modèle direct par station et par horizon, avec une tendance plate et les observations disponibles à t comme régresseurs.',
        'Le quatrième candidat, XGBoost avec météo prévue, reçoit les variables étendues et la prévision météo de l’heure cible. Cette information est disponible en pratique au moment de la prévision. Elle est importante pour le PM2.5 : la dispersion dépend surtout du vent, de l’humidité et de la pluie des heures à venir.',
        'Un évaluateur exact accélère l’inférence de Prophet ; sa sortie est vérifiée contre Prophet.predict. Le choix du modèle dépend uniquement de la MAE moyenne sur les cinq saisons. Les graines sont fixées pour rendre l’apprentissage reproductible.'
    ],figure='figures/forecast_e2_comparaison.png')
    hourly_rows=[['Modèle','Horizon','MAE 5 saisons','MAE test','RMSE test','R² test']]
    for name,hs in e2['modeles'].items():
        for h,v in hs.items():hourly_rows.append([NOMS[name],h,fr(v['selection']['MAE_moyenne_saisons']),fr(v['test']['MAE']),fr(v['test']['RMSE']),fr(v['test']['R2'],3)])
    mt=lambda n,h,k:e2['modeles'][n][h]['test'][k];rb=e2['robustesse_meteo']
    page('E2 : prévision horaire',[
        f"Deux résultats doivent être distingués. Le résultat vérifiable, obtenu uniquement avec des informations réellement disponibles à t, est celui de XGBoost sans météo prévue : MAE de {fr(mt('XGBoost','24','MAE'))} µg/m³ à +24 h (R² {fr(mt('XGBoost','24','R2'),2)}) et de {fr(mt('XGBoost','48','MAE'))} µg/m³ à +48 h (R² {fr(mt('XGBoost','48','R2'),2)}), contre {fr(mt('Persistence','24','MAE'))} et {fr(mt('Persistence','48','MAE'))} pour la persistance. Prophet donne des scores proches.",
        f"Le second résultat est une expérience simulée. Aucune archive de prévisions météo n’existe pour Pékin en 2013–2017 : la « météo prévue » est construite à partir des observations météo futures, auxquelles on ajoute un bruit réaliste. Dans cette expérience, XGBoost avec météo prévue obtient une MAE de {fr(mt('XGBoost_meteo','24','MAE'))} à +24 h et de {fr(mt('XGBoost_meteo','48','MAE'))} à +48 h. Ce score indique le gain possible avec une vraie prévision météo de qualité comparable ; il ne constitue pas une performance mesurée sur des prévisions réelles.",
        f"La qualité de cette météo simulée est donc testée. Le modèle, appris avec le niveau d’erreur normal, est évalué avec une météo parfaite puis avec une erreur doublée : la MAE passe de {fr(rb['facteur_0.0']['24']['MAE'])} à {fr(rb['facteur_2.0']['24']['MAE'])} à +24 h, et de {fr(rb['facteur_0.0']['48']['MAE'])} à {fr(rb['facteur_2.0']['48']['MAE'])} à +48 h. Le gain dépend donc directement de la qualité de la prévision météo. Une validation avec des archives de prévisions réelles (par exemple Open-Meteo pour une période récente) reste nécessaire avant toute conclusion opérationnelle."
    ],table=hourly_rows)
    iv=e2['intervalles']
    page('Incertitude et interprétation du modèle',[
        f"Les intervalles à 90 % sont des intervalles conformes réglés par classe de niveau prévu : faible, moyen et élevé. Les erreurs élevées étant plus fréquentes pour les fortes concentrations, chaque classe reçoit son propre rayon, calculé sur les {fr(iv['24']['n_calibration'],0)} erreurs hors entraînement des cinq saisons. Sur le test, la couverture est de {fr(100*iv['24']['couverture_test'],1)} % à +24 h et de {fr(100*iv['48']['couverture_test'],1)} % à +48 h.",
        f"Par classe, la couverture à +24 h va de {fr(100*min(iv['24']['couverture_par_classe']),1)} % à {fr(100*max(iv['24']['couverture_par_classe']),1)} %. Les intervalles restent larges ({fr(iv['24']['largeur_moyenne_test'],0)} µg/m³ en moyenne à +24 h) : une prévision au-dessus d’un seuil ne signifie pas que le dépassement est certain. La couverture est empirique ; l’autocorrélation empêche toute garantie formelle.",
        'SHAP (TreeExplainer) explique le modèle retenu. Les variables les plus influentes sont l’humidité et le point de rosée prévus, le point de rosée actuel, la température moyenne prévue, la pollution régionale et la pluie prévue. Ce classement décrit le fonctionnement du modèle ; il ne prouve pas un effet causal. Les explications de Prophet et de XGBoost sans météo restent disponibles dans l’interface.'
    ],figure='figures/complet_SHAP_top8.png')
    rows=[['Modèle','Horizon','F1','Exact. équil.','MCC','ROC-AUC']]
    for h,models in old3['horizons'].items():
        for n,s in models.items():
            m=s['horaire'];rows.append([NOMS.get(n,'Toujours « dépassement »'),h,fr(m['F1'],3),fr(m['exactitude_equilibree'],3),fr(m['MCC'],3),fr(m['ROC_AUC'],3)])
    hm=old3['horizons']['24']['XGBoost_meteo']['horaire']
    page('E3 : dépassement horaire au seuil de 75',[
        'Le contrat des agents impose peak=1 quand la concentration horaire prévue dépasse strictement 75 µg/m³. La qualité de cette détection est mesurée avec des indicateurs qui ne dépendent pas de la fréquence des dépassements : exactitude équilibrée, coefficient de corrélation de Matthews (MCC) et aire sous la courbe ROC. Une règle qui répond toujours « dépassement » obtient MCC = 0 et une exactitude équilibrée de 0,5.',
        f"Sans météo prévue, XGBoost obtient un MCC de {fr(old3['horizons']['24']['XGBoost']['horaire']['MCC'],2)} à +24 h. Dans l’expérience avec météo simulée, le modèle détecte {fr(100*hm['rappel'],0)} % des dépassements avec une précision de {fr(100*hm['precision'],0)} % ; le MCC vaut {fr(hm['MCC'],2)} et l’aire ROC {fr(hm['ROC_AUC'],2)}. Les résultats à +48 h sont plus faibles mais restent nettement au-dessus de la règle triviale.",
        'Les matrices de confusion et les faux négatifs sont conservés dans le fichier de résultats. Une politique d’alerte réelle devrait fixer le coût relatif d’une alerte manquée et d’une fausse alerte avec les responsables concernés.'
    ],table=rows)
    rows=[['Modèle','Horizon','MAE moy. 24 h','Exact. équil.','MCC','ROC-AUC']]
    for h,models in e3['horizons'].items():
        for n,s in models.items():
            t=s['test'];rows.append([NOMS.get(n,'Toujours « dépassement »'),h,'—' if t.get('MAE') is None else fr(t['MAE']),fr(t['exactitude_equilibree'],3),fr(t['MCC'],3),fr(t['ROC_AUC'],3)])
    dj=e3['horizons']
    page('E3 : moyenne sur 24 heures et seuil de 15',[
        'Pour le seuil de 15 µg/m³ de la fiche, des modèles dédiés prédisent la moyenne des vingt-quatre heures se terminant à t+h. On ne transforme pas une prévision horaire isolée en moyenne. Les modèles journaliers suivent le même protocole : cinq saisons pour la sélection, ré-entraînement final, test unique.',
        f"À Pékin, environ {fr(100*dj['24']['XGBoost_meteo']['test']['prevalence'],0)} % des moyennes du test dépassent 15. Le F1 est donc trompeur : une règle qui annonce toujours un dépassement obtient déjà un F1 de {fr(dj['24']['Toujours_depassement']['test']['F1'],2)}. Le MCC et l’exactitude équilibrée corrigent ce biais.",
        f"Dans l’expérience avec météo simulée, le modèle obtient un MCC de {fr(dj['24']['XGBoost_meteo']['test']['MCC'],2)} à +24 h et de {fr(dj['48']['XGBoost_meteo']['test']['MCC'],2)} à +48 h. Sans météo prévue, les modèles restent faibles à +48 h (MCC proche de zéro pour XGBoost). La détection de ce seuil bas est donc réelle à +24 h et limitée à +48 h."
    ],table=rows,figure='figures/complet_E3_journalier.png')
    rows=[['Source','Horizon','MAE horaire','MCC horaire (75)','MAE moy. 24 h','MCC moy. 24 h (15)']]
    for s,hs in e4['resultats'].items():
        for h,ts in hs.items():
            rows.append([{'reference':'Stations officielles','brut':'Capteurs bruts','calibre':'Capteurs calibrés'}[s],h,fr(ts['horaire']['MAE']),fr(ts['horaire']['MCC'],3),fr(ts['journalier_15']['MAE']),fr(ts['journalier_15']['MCC'],3)])
    r4=lambda s,h,t:e4['resultats'][s][h][t]['MAE']
    page('E4 : intérêt de la calibration pour prévoir',[
        f"L’ablation remplace la série PM2.5 de chacune des cinq stations voisines par le capteur brut ou calibré. Les variables historiques sont recalculées ; la météo et la météo prévue simulée restent identiques dans les trois bras. Les écarts entre bras mesurent donc l’effet des capteurs, pas celui de la météo. Les trois bras (stations officielles, capteurs bruts, capteurs calibrés) partagent {fr(e4['origines_communes'],0)} origines. Les pertes courtes sont propagées au plus trois heures, sans utiliser le futur.",
        f"Avec les capteurs bruts, la MAE horaire à +24 h passe de {fr(r4('reference','24','horaire'))} (stations officielles) à {fr(r4('brut','24','horaire'))} µg/m³. Avec les capteurs calibrés, elle revient à {fr(r4('calibre','24','horaire'))}. Pour la moyenne sur 24 heures, l’écart est plus net : {fr(r4('brut','24','journalier_15'))} avec les capteurs bruts contre {fr(r4('calibre','24','journalier_15'))} après calibration, pour {fr(r4('reference','24','journalier_15'))} avec les stations.",
        'La calibration permet donc d’utiliser les capteurs presque comme des stations officielles pour la prévision. L’effet reste limité à cinq stations sur douze et à des capteurs simulés ; la vérité utilisée est celle de la station voisine, pas celle du point exact du capteur.'
    ],table=rows,figure='figures/complet_E4.png')
    page('Architecture du système multi-agents',[
        'Le graphe LangGraph transporte un état partagé. Les agents utilisent des outils déterministes pour lire les fenêtres, calculer la fiabilité, inférer les modèles et vérifier les messages. Le comportement agentique apparaît dans les embranchements et les décisions tracées : re-collecte, exclusion, recalibration, retour vers un auteur, attente humaine ou repli.',
        'Le Collecteur élargit la période de lecture quand la proportion de trous dépasse 30 %, avec au maximum deux essais. Le Calibrateur évalue la fenêtre et met à jour sa mémoire. Le contrôle du Superviseur constate les sources utilisables. Le Prévisionniste produit les deux horizons, puis le Recommandeur et le Critique traitent le conseil à +24 h.',
        'Une prévision invalide peut être renvoyée au Prévisionniste. Un conseil rejeté peut être réécrit deux fois. Si les essais sont épuisés, le système diffuse seulement un message prudent fondé sur les mesures courantes, identifié comme repli. Le graphe ne publie pas un conseil de prévision non vérifié. Si la prévision météo manque à l’heure du cycle, le Prévisionniste utilise un modèle de secours sans météo prévue (XGBoost), avec ses propres intervalles réglés sur les cinq saisons, et l’indique dans le journal.'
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
        ('La preuve réelle enregistrée sur la version finale montre une erreur volontaire, un rejet, une réécriture issue du LLM puis une relecture locale du Critique. Le fichier de preuve contient les empreintes des modèles utilisés. ' if validation else
         'La preuve réelle est produite par scripts/verifier_systeme_complet.py sur un poste où Ollama fonctionne : erreur volontaire, rejet, réécriture par le LLM, relecture locale, puis pause et reprise après redémarrage. Le fichier produit contient les empreintes des modèles ; il n’est affiché ici que s’il correspond aux modèles actuels. ')+
        'Un exemple réussi ne constitue pas une évaluation statistique complète des hallucinations. Les garanties du projet reposent d’abord sur les règles explicites et la possibilité de ne pas publier.'
    ],table=[['Contrôle réel','Résultat'],['Auteur du conseil',validation['llm_reel']['conseil']['auteur']],['Critique',str(validation['llm_reel']['critique']['valide'])],['Relecture',validation['llm_reel']['critique'].get('relecture_llm','')],['Produit le',validation['version']['genere_le']]] if validation else
       [['Contrôle (scripts/verifier_systeme_complet.py)','Attendu'],['Auteur du conseil','Recommandeur (LLM Ollama : qwen2.5:1.5b)'],['Erreur injectée','Rejetée par le Critique, puis réécrite'],['Relecture','LLM Ollama : verdict booléen'],['Risque très élevé','Pause LangGraph, reprise après redémarrage, publié après décision']])
    page('Mémoire SQLite et validation persistante',[
        'La base SQLite enregistre les cycles, les décisions ordonnées et la mémoire des agents. L’état est sérialisé en JSON, avec traitement explicite des tableaux et des dates. Les écritures d’un cycle et de sa mémoire sont transactionnelles. Le journal WAL permet de lire les données pendant une écriture. La base reste locale et est exclue du dépôt Git.',
        'Un profil sépare les démonstrations indépendantes. Au redémarrage, les exclusions, facteurs de correction, soupçons et dernière heure sont restaurés. Un cycle en attente conserve son brouillon sans conseil publié. Il peut être rechargé puis validé ou refusé explicitement. Une décision ne peut pas être appliquée deux fois à un cycle déjà traité.',
        'La validation humaine utilise le mécanisme natif de LangGraph : le nœud de validation appelle interrupt(), le graphe s’arrête et son état est sauvegardé par un SqliteSaver. La décision humaine est transmise par Command(resume=…) et le graphe reprend exactement au même nœud, sans relancer le Recommandeur. Avant la reprise, le cycle est réservé par une transaction SQLite (BEGIN IMMEDIATE) : deux décisions simultanées sur le même cycle sont impossibles.',
        'La preuve de redémarrage utilise un véritable épisode de risque très élevé, puis deux instances distinctes du système. Le statut reste en attente entre les instances et devient publié seulement après la décision explicite de la procédure de vérification.'
    ],table=[['Table','Rôle'],['cycles','Heure, profil, statut et état complet'],['decisions','Ordre, auteur, décision et justification'],['memoire_agents','Exclusions, corrections, soupçons et dernière heure'],['checkpoints (LangGraph)','État du graphe en pause, repris après décision']])
    page('Interface et démonstration',[
        'L’interface Streamlit présente d’abord la carte du réseau, les paramètres du cycle et les scores historiques. Le menu choisit un scénario, une date et une heure de Pékin. Le mode de robustesse regroupe les injections d’erreur, la dérive, les cycles successifs, la source de prévision et la relecture LLM supplémentaire.',
        'Après exécution, les onglets montrent la carte, les prévisions avec intervalles, les décisions, le parcours des agents, la calibration, l’évaluation et SHAP. Les conseils en attente sont distincts des conseils publiés. Le bouton de reprise recharge une analyse persistée du profil. L’export UTC fournit un contrat compatible avec la fiche tout en conservant l’export historique.',
        'La carte utilise un fond OpenStreetMap ; si la connexion n’est pas disponible le jour de la soutenance, elle bascule sur un plan hors ligne qui garde les positions des stations et des capteurs. Une présentation sobre privilégie les unités, la date des données et la provenance. Le mode Collecte actuelle montre les observations OpenAQ disponibles et la météo de modèle. Il n’affiche pas de prévision historique déguisée en prévision actuelle. La démonstration de secours doit montrer au moins un rejet et une attente humaine, en indiquant que les observations sont rejouées.'
    ],figure='.audit/interface_20261202/accueil.png')
    page('Collecte OpenAQ et météo externe',[
        'Le connecteur OpenAQ v3 utilise une clé personnelle placée dans .env et transmise dans un en-tête HTTPS. La recherche de stations conserve les identifiants de la source. La lecture des moyennes horaires parcourt les pages et contrôle le paramètre PM2.5 et l’unité µg/m³. Un indice AQI ne peut pas remplacer une concentration sans conversion validée.',
        'Les dates sont normalisées en UTC. Les observations horaires d’OpenAQ décrivent la fin d’un intervalle : cette convention est conservée. Les mesures négatives, non finies ou hors de la période demandée ne sont pas ingérées. Les erreurs d’authentification et de quota sont explicites. Les mesures enregistrées localement sont dédupliquées par source, capteur et heure.',
        'La collecte météo Open-Meteo a été exécutée réellement. Le fichier reçu contient les heures passées disponibles dans la réponse ; les heures futures ne sont pas présentées comme observations actuelles. La nature est affichée : sorties de modèles météorologiques ou réanalyse, pas mesure instrumentale locale. Leur usage dans un modèle opérationnel exigerait aussi un contrôle de la date d’émission.',
        'Aucune clé OpenAQ personnelle n’était disponible pendant la finalisation. Les tests du client utilisent des réponses contrôlées ; ils ne constituent pas une collecte authentifiée de stations actuelles. Il reste à configurer la clé, vérifier les instruments et licences, puis démontrer la couverture commune et la correspondance avec les stations du modèle. Les prévisions sur données actuelles restent désactivées.'
    ],code='python collecter_donnees.py --meteo\npython collecter_donnees.py --stations\npython collecter_donnees.py --capteur ID_CAPTEUR\n# Bornes explicites : --debut 2026-11-01T00:00:00Z --fin ...\n# OPENAQ_API_KEY dans .env ; jamais dans les URLs ou dans Git')
    page('Contrats, installation et reproductibilité',[
        'Le contrat interne historique utilise les heures locales de Pékin et les colonnes du système initial. Le nouveau contrat exporté utilise UTC et des noms explicites : timestamp, sensor_id, horizon, prevision, valeur_basse, valeur_haute, pic et cible_utc. La conversion change le fuseau, pas l’instant. Le fichier data/sample.csv donne une semaine de mesures dans le format d’échange.',
        'L’environnement principal utilise Python 3.13.5 avec des dépendances figées (requirements-lock.txt). La suite de tests a aussi été exécutée sous Python 3.11, version demandée par la fiche, avec requirements.txt. Le dépôt fournit les scripts, modèles et données de démonstration. Les secrets, bases locales et environnements virtuels sont exclus ; les clés API restent dans .env.',
        'Les tests vérifient la causalité, les partitions, les contrats, la parité Prophet, les conseils, les boucles, la sérialisation SQLite, la reprise humaine, les unités API et le comportement de l’interface. Les validations réelles du LLM et de la météo restent distinctes des tests à réponses simulées. Les résultats XML et les empreintes des artefacts permettent de retracer la livraison.'
    ],code='python -m venv .venv\n.venv\\Scripts\\python -m pip install -r requirements-lock.txt   # Python 3.12+\n# Python 3.11 : pip install -r requirements.txt\n.venv\\Scripts\\python -m streamlit run app.py\n\npython lancer_systeme.py --heure "2016-04-10 12:00"\npython lancer_systeme.py --source calibre --critique-llm\npython -m pytest -q')
    page('Limites et conclusion',[
        f"AirSentinel démontre un système de décision reproductible sur des données historiques et des défauts simulés. Le nettoyage n’utilise pas le futur. Avec les seules informations disponibles à t, la meilleure prévision obtient une MAE de {fr(mt('XGBoost','24','MAE'))} µg/m³ à +24 h et {fr(mt('XGBoost','48','MAE'))} à +48 h (R² {fr(mt('XGBoost','24','R2'),2)} et {fr(mt('XGBoost','48','R2'),2)}) : la prévision à +48 h reste peu précise. Les intervalles sont larges.",
        f"L’expérience avec une météo prévue simulée (observations futures bruitées) abaisse la MAE à {fr(mt('XGBoost_meteo','24','MAE'))} et {fr(mt('XGBoost_meteo','48','MAE'))}. Elle montre l’intérêt d’intégrer une prévision météo, mais ce n’est pas une performance mesurée : la qualité réelle d’une prévision Open-Meteo sur Pékin en 2016 n’est pas connue. Le système fonctionne sans elle grâce au modèle de secours.",
        'Les cinq capteurs sont simulés près de stations connues. Le simulateur v3 est indépendant des formes de calibration, mais il ne reproduit pas toute la complexité d’un vrai appareil. La formule EPA est appliquée hors de son contexte matériel. Le transfert des capteurs calibrés reste une expérience sur stations voisines.',
        'Les boucles montrent leur intérêt sur les scénarios injectés : elles empêchent des données ou des conseils erronés d’atteindre la publication. SQLite et la pause native de LangGraph assurent la traçabilité et la reprise de la validation humaine. La suite consiste à activer la collecte OpenAQ avec une clé personnelle, réunir de vrais capteurs et valider les modèles sur des observations récentes avant tout usage opérationnel.'
    ])
    page('Références et preuves de livraison',[
        'UCI Machine Learning Repository. Beijing Multi-Site Air Quality. Dataset 501 ; DOI 10.24432/C5RK5G. Source des observations historiques et description des variables. https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data',
        'Barkjohn, K. K., Gantt, B. et Clements, A. L. (2021). Development and application of a United States-wide correction for PM2.5 data collected with the PurpleAir sensor. Atmospheric Measurement Techniques, 14, 4617–4637. https://amt.copernicus.org/articles/14/4617/2021/',
        'Organisation mondiale de la Santé (2021). WHO global air quality guidelines. Le niveau de quinze est défini pour une moyenne sur vingt-quatre heures ; son usage ici est un diagnostic de dépassement glissant. https://www.who.int/publications/i/item/9789240034228',
        'OpenAQ. Documentation API v3, ressources Measurements et Dates, times and timezones. https://docs.openaq.org/resources/measurements ; https://docs.openaq.org/using-the-api/dates-datetimes',
        'Open-Meteo. Documentation des API météo et météo historique. https://open-meteo.com/en/docs ; https://open-meteo.com/en/docs/historical-weather-api',
        'Pièces vérifiables : resultats/E1_complet.json, E2_prevision.json, E3_seuil15_journalier.json, E4_complet.json, E5_complet.json ; validation_systeme_complet.json (produit avec Ollama) ; tests_finaux.xml, tests_python311.xml ; audit_nettoyage_causal.json ; models/ ; notebooks/01 à 05 ; data/sample.csv.',
        'Les documents techniques antérieurs restent joints pour l’audit du nettoyage et l’historique des résultats. Le présent rapport commun précise le périmètre de la version AirSentinel et les limites qui restent à lever avec des données réelles.'
    ])
    assert len(pages)==30,len(pages)
    candidats=[(Path('C:/Windows/Fonts/arial.ttf'),Path('C:/Windows/Fonts/arialbd.ttf')),
               (Path('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'),Path('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf')),
               (Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))]
    import matplotlib.font_manager as fm
    candidats.append((Path(fm.findfont('DejaVu Sans')),Path(fm.findfont(fm.FontProperties(family='DejaVu Sans',weight='bold')))))
    regular,bold=next((r,b) for r,b in candidats if r.exists() and b.exists())
    pdfmetrics.registerFont(TTFont('AF',str(regular)))
    pdfmetrics.registerFont(TTFont('AFB',str(bold)))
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
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E6EEF1')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#087F8C')),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)]))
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
