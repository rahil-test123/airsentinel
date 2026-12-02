"""Rapports v2 générés à partir des audits et résultats exécutés."""
import base64
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from html import escape
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.rapport_rahil import pdf_report

ROOT=Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8'))


def table(rows):
    return pd.DataFrame(rows).round(4).to_markdown(index=False)


def quality_figures():
    ref=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])
    lc=pd.read_csv('data/low_cost_raw.csv',parse_dates=['timestamp'])
    plt.rcParams.update({'font.family':'DejaVu Sans','figure.dpi':150,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15})
    def save(name):
        plt.tight_layout();plt.savefig('figures/'+name,bbox_inches='tight');plt.close()
    rates=pd.crosstab(ref.station,ref.pm25_flag,normalize='index').reindex(columns=[1,2],fill_value=0)*100
    rates.columns=['Estimation spatiale à t','Dernière valeur connue']
    rates.plot.barh(stacked=True,color=['#5457D6','#0F9A85'],figsize=(8,4.5))
    plt.xlabel('% des observations de la station');plt.title('PM2.5 complété sans observation future');save('1_valeurs_completees.png')
    g=ref[ref.station.eq('Wanshouxigong')&ref.timestamp.between('2016-06-22','2016-07-02')]
    fig,ax=plt.subplots(figsize=(9,3.8));ax.plot(g.timestamp,g.pm25,color='#5457D6',label='Série causale')
    measured=g.pm25_flag.eq(0);ax.scatter(g.loc[measured,'timestamp'],g.loc[measured,'pm25'],s=6,color='#0F9A85',label='Mesures conservées')
    ax.set(title='Exemple de complétion causale : Wanshouxigong',ylabel='PM2.5 (µg/m³)');ax.legend();fig.autofmt_xdate();save('2_exemple_trou_comble.png')
    paired=lc.merge(ref[['timestamp','station','pm25']],left_on=['timestamp','station_ref'],right_on=['timestamp','station'])
    sample=paired[paired.sim_fault.eq(0)&paired.pm25_raw.notna()].sample(2500,random_state=42)
    fig,ax=plt.subplots(figsize=(6.5,4));points=ax.scatter(sample.pm25,sample.pm25_raw,c=sample.humidity,cmap='viridis',s=5,alpha=.5)
    ax.plot([0,500],[0,500],'--',color='#333');ax.set(xlabel='Station officielle (µg/m³)',ylabel='Capteur simulé brut (µg/m³)',title='Capteurs simulés : surestimation et humidité')
    fig.colorbar(points,ax=ax,label='Humidité (%)');save('3_bas_cout_vs_reference.png')
    z=paired[paired.sensor_id.eq('LC_Guanyuan')&paired.timestamp.between('2016-05-20','2016-07-05')].copy()
    z['ratio']=z.pm25_raw/z.pm25.clip(lower=10)
    ratio=z.groupby(pd.Grouper(key='timestamp',freq='D')).ratio.median()
    fig,ax=plt.subplots(figsize=(9,3.5));ax.plot(ratio.index,ratio,color='#5457D6')
    ax.axvspan(pd.Timestamp('2016-06-01'),pd.Timestamp('2016-06-22'),alpha=.15,color='#E2603A')
    ax.set(title='Panne simulée de LC_Guanyuan, paramètres inchangés',ylabel='Rapport médian capteur / référence');save('4_panne_simulee.png')
    fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    ref.groupby('hour').pm25.mean().plot(ax=axes[0],color='#5457D6');axes[0].set(title='Cycle horaire local UTC+8',ylabel='PM2.5 moyen (µg/m³)',xlabel='Heure')
    ref.groupby('month').pm25.mean().plot.bar(ax=axes[1],color='#5457D6',rot=0);axes[1].set(title='Cycle mensuel',ylabel='PM2.5 moyen (µg/m³)',xlabel='Mois');save('5_cycles_pm25.png')


def quality_report():
    j=load('data/journal_nettoyage.json');audit=load('resultats/audit_nettoyage_causal.json')
    d=pd.read_csv('data/reference_clean.csv')
    rows=[]
    for hours,result in audit['completion'].items():
        for name,m in result['methodes'].items():
            rows.append({'Trou h':int(hours),'Méthode':name,'Heures cachées':m['n'],'MAE µg/m³':m['MAE'],'RMSE':m['RMSE'],'R²':m['R2']})
    md='\n\n'.join([
        '# Rapport qualité des données - Nettoyage causal v2',
        'Projet 31 - Zineb et Rahil - mise à jour autorisée du 1er décembre 2026. Beijing Multi-Site Air Quality (UCI). Les données historiques sont rejouées; les quatre capteurs bas coût sont simulés.',
        '## Structure et provenance',
        f'{len(d):,} lignes, 12 stations officielles, 35 064 heures par station, mars 2013 à février 2017, heure locale de Pékin UTC+8. Noms et ordre des 28 colonnes, split et seuil de pic 75 conservés. Les 12 CSV UCI originaux sont identifiés par SHA256 dans journal_nettoyage.json. La graine 42, les paramètres et le code de simulation sont inchangés.',
        '## Règle causale',
        'Pour traiter une heure t, seules les observations aux heures <=t sont autorisées. Les autres stations à t peuvent être utilisées. Le test du préfixe compare le nettoyage tronqué au nettoyage complet; la perturbation du futur vérifie séparément que le passé reste identique.',
        '## Corrections appliquées',
        'Détection des pics isolés à partir de la médiane des six heures précédentes, décalée de 1 h. Critères simultanés conservés : valeur >4 fois cette médiane, écart >150 et >3 fois la médiane des autres stations à t. Un blocage est détecté seulement à partir de la douzième heure déjà écoulée, pour une valeur >10.',
        'Complétion : estimation spatiale contemporaine, avec rapport station/ville sur les 30 jours strictement précédents; puis dernière valeur connue. Le rapport utilise un report du dernier rapport valide et 1 si le passé est insuffisant. Aucune observation future n’est utilisée. Les divisions par zéro sont protégées.',
        'Température et point de rosée : un écart spatial additif passé remplace le rapport, inadapté aux valeurs signées proches de zéro. Les valeurs négatives sont conservées. Le minimum de température est '+str(d.temperature.min())+' °C; celui du point de rosée '+str(d.dewpoint.min())+' °C.',
        'La borne finale à zéro concerne seulement les variables physiquement non négatives. Les estimations spatiales dépassant les seuils fixes du vérificateur sont rejetées, puis remplacées par le passé connu : '+str(j['estimations_spatiales_hors_plage'])+'. Aucune borne n’est apprise sur l’ensemble futur. Si ni source contemporaine ni passé n’existe, le script échoue explicitement avant écriture au lieu de fabriquer une valeur.',
        '## Nouvelle provenance PM2.5',
        table([{'Code':0,'Signification':'Mesuré, conservé','Pourcentage':float(d.pm25_flag.eq(0).mean()*100)},
               {'Code':1,'Signification':'Estimation spatiale à t','Pourcentage':float(d.pm25_flag.eq(1).mean()*100)},
               {'Code':2,'Signification':'Dernière valeur connue','Pourcentage':float(d.pm25_flag.eq(2).mean()*100)}]),
        '## Qualité de la complétion : comparaison appariée',
        audit['protocole_completion'],table(rows),audit['limite_completion'],
        'La complétion de trous courts est moins précise lorsqu’elle ne connaît plus leur borne future. C’est le coût mesuré de la causalité. L’effet sur la prévision est évalué séparément après réentraînement, et non supposé nul parce que seule une petite part des données est complétée.',
        '## Contrôles exécutés',
        'verifier_donnees.py : tous les contrôles passent, y compris 420 768 lignes, absence de doublons et de trous dans les colonnes utiles, mesures flag=0 inchangées, plages physiques, split chronologique et simulation. Le script renvoie un code non nul en cas d’échec. Recherche des trois méthodes interdites : aucune occurrence dans le script corrigé.',
        table(audit['comparaison_prefixes']),
        'La perturbation des valeurs futures après le 1er décembre 2015 laisse toutes les valeurs nettoyées antérieures inchangées. Le code et la graine de simulation sont comparés à la version initiale et identiques.',
        '## Source et reproductibilité',
        'UCI, Beijing Multi-Site Air Quality, DOI 10.24432/C5RK5G, licence CC BY 4.0. https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data',
        'Commandes : python nettoyage_donnees.py --entree PRSA_Data_20130301-20170228 --sortie data ; python verifier_donnees.py --donnees data ; python scripts/auditer_nettoyage.py. L’ancienne version complète est conservée dans livrables/projet31_rahil_avant_correction_20261201.zip.'
    ])+'\n'
    (ROOT/'RAPPORT_QUALITE_CAUSAL.md').write_text(md,encoding='utf-8')
    images=''.join('<figure><img src="data:image/png;base64,'+base64.b64encode((ROOT/'figures'/n).read_bytes()).decode()+'"/></figure>' for n in
                   ['1_valeurs_completees.png','2_exemple_trou_comble.png','3_bas_cout_vs_reference.png','4_panne_simulee.png','5_cycles_pm25.png'])
    html='<!doctype html><html lang="fr"><meta charset="utf-8"><title>Qualité causale - Projet 31</title><style>body{font:16px/1.6 Arial;color:#1c2033;max-width:1000px;margin:40px auto;padding:24px}h1,h2{color:#5457d6}section{white-space:pre-wrap;margin:20px 0}img{width:100%}figure{border:1px solid #e3e6ee;border-radius:14px;padding:20px}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{padding:10px;border-bottom:1px solid #e3e6ee;text-align:left}th{background:#ececfc}tr:nth-child(even){background:#f7f8fb}</style>'
    for block in md.split('\n\n'):
        if block.startswith('# '):html+='<h1>'+escape(block[2:])+'</h1>'
        elif block.startswith('## '):html+='<h2>'+escape(block[3:])+'</h2>'
        elif block.startswith('|'):
            html+='<table>'
            for i,line in enumerate(block.splitlines()):
                if i==1:continue
                tag='th' if i==0 else 'td'
                html+='<tr>'+''.join('<'+tag+'>'+escape(v.strip())+'</'+tag+'>' for v in line.strip('|').split('|'))+'</tr>'
            html+='</table>'
        else:html+='<section>'+escape(block)+'</section>'
    (ROOT/'rapport_qualite_donnees.html').write_text(html+images+'</html>',encoding='utf-8')
    pdf_report(md,output=ROOT/'rapport_qualite_donnees.pdf',annexes=[
        ('1_valeurs_completees.png','Provenance des valeurs de PM2.5'),
        ('2_exemple_trou_comble.png','Exemple de complétion causale'),
        ('3_bas_cout_vs_reference.png','Capteurs bas coût simulés'),
        ('4_panne_simulee.png','Panne simulée conservée'),
        ('5_cycles_pm25.png','Cycles horaires et mensuels')])
    return md


def correction_report():
    comp=load('resultats/comparaison_correction_causale.json');audit=load('resultats/audit_nettoyage_causal.json');e2=load('resultats/E2_prevision.json')
    rows=[]
    for h,v in comp['horizons'].items():
        for period in ['avant','causal']:
            m=v['tous_les_tests'][period]
            rows.append({'Version':period,'Horizon':int(h),'n':m['n'],'MAE':m['MAE'],'RMSE':m['RMSE'],'R²':m['R2']})
    md=['# Correction du nettoyage et impact expérimental',
        'Projet 31 - Rahil et Zineb - 1er décembre 2026. Branche codex/nettoyage-causal. L’ancienne livraison reste archivée intégralement.',
        '## Corrections et preuves',
        'Les cinq points du prompt ont été corrigés. Les valeurs météo négatives sont préservées, les rapports sont protégés à zéro, et les estimations spatiales hors plages fixes sont rejetées au profit du passé connu. Les fonctions de simulation, la graine 42, les colonnes, le split et le seuil 75 sont inchangés. Le code des agents, du Superviseur, de main.py, du script de calibration et des démos est conservé.',
        'La recherche des méthodes interdites est vide. Les tests par préfixe et perturbation future passent sur les données réelles. Les anciens résultats sont dans resultats/historique/ et dans l’archive de sauvegarde.',
        '## Complétion appariée',
        table([{'Trou h':h,'Méthode':name,**{k:m[k] for k in ['n','MAE','RMSE','R2']}} for h,v in audit['completion'].items() for name,m in v['methodes'].items()]),
        audit['limite_completion'],
        '## Prévision : toutes les observations test',table(rows),
        'Les modèles sont réentraînés avec les mêmes hyperparamètres et les mêmes partitions purgées. La sélection utilise uniquement la validation. Avant : '+str(comp['avant_selection'])+' ; après : '+str(comp['causal_selection'])+'.',
        '## Prévision : mêmes cibles réellement mesurées dans les deux versions']
    for h,v in comp['horizons'].items():
        p=v['mesures_communes_modele_retenu']
        md.extend([table([{'Horizon':h,'Version':name,**m} for name,m in [('avant',p['avant']),('causal',p['causal'])]]),
            f'Delta de MAE à +{h} h : {p["delta_MAE"]:+.5f} µg/m³ ({p["delta_MAE_pct"]:+.4f} %). Intervalle bootstrap hebdomadaire 95 % : {p["IC95_delta_MAE_bootstrap_semaines"]}. Les flags sont ceux du timestamp cible t+h, pas ceux de l’origine t.'])
    md.extend(['## Interprétation',
        'La suppression de la connaissance du futur dégrade la complétion des trous courts dans le test apparié. La stabilité de la prévision doit être jugée sur les deltas réellement mesurés et leurs intervalles ci-dessus. Un faible pourcentage de valeurs complétées ne prouve pas un effet faible : les retards et glissements propagent ces valeurs à plusieurs origines.',
        '## Calibration E1',table([{'Version':version,'Méthode':name,**m} for version,e in comp['E1'].items() for name,m in e['E1_test'].items()]),
        'Le script original entrainer_calibrateur.py a été exécuté sans modification sur les nouvelles données. Les empreintes des données, du modèle et du script, ainsi que les dates de sélection et de réentraînement sur split=train, sont enregistrées dans models/calibrateur_provenance.json.'])
    if 'E5' in comp:
        md.extend(['## Boucles E5 : comparaison annuelle avec les mêmes agents',
            comp['E5']['periode']+'. '+comp['E5']['mode_conseil']+'.',
            table([{'Version':version,'Configuration':name,**{k:m[k] for k in ['cycles','erreur_moyenne_valeurs_capteurs_publiees','conseils_faux_publies','redactions_par_cycle','recalibrations']}}
                   for version in ['avant_agents_rahil','causal_agents_rahil'] for name,m in comp['E5'][version].items()]),
            'Les chiffres initiaux de Zineb avec agents provisoires sont conservés séparément. Ils ne permettent pas d’isoler le seul effet du nettoyage. Les conseils de cette expérience annuelle sont déterministes et explicitement étiquetés; le LLM réel est vérifié séparément dans les tests d’intégration.'])
        old_h=comp['E5']['avant_agents_rahil']['avec_boucles']['validations_humaines']
        new_h=comp['E5']['causal_agents_rahil']['avec_boucles']['validations_humaines']
        md.append(f'Le passage par la validation humaine automatique de démonstration concerne {old_h} cycles avant et {new_h} après correction. Les sorties ne sont donc pas strictement identiques; les faibles variations près des seuils sont conservées et signalées.')
    md.extend(['## Limites',
        'Capteurs bas coût simulés; erreurs de complétion restantes; intervalles empiriques dépendants de la saison de calibration; validation sur un seul découpage historique; météorologie supposée disponible à t sans délai d’ingestion. Le contrat en ligne fenetre_ref demeure inchangé; E4 reste hors ligne. Aucun résultat ne constitue une preuve de causalité physique.',
        '## Phrase de soutenance',
        '« Nous avons rendu le nettoyage causal : chaque heure utilise uniquement les observations passées et celles des autres stations disponibles au même instant. »'])
    text='\n\n'.join(md)+'\n'
    (ROOT/'CORRECTION_NETTOYAGE_CAUSAL.md').write_text(text,encoding='utf-8')
    pdf_report(text,output=ROOT/'output/pdf/Correction_Nettoyage_Causal.pdf',annexes=False)
    return text


def technical_report():
    e2=load('resultats/E2_prevision.json');e3=load('resultats/E3_detection_pics.json');e4=load('resultats/E4_preparation.json')
    rows=[]
    for name,hs in e2['modeles'].items():
        for h,v in hs.items():
            rows.append({'Modèle':name,'Horizon':h,'MAE validation':v['selection']['MAE'],'MAE test':v['test']['MAE'],
                'RMSE test':v['test']['RMSE'],'R2 test':v['test']['R2'],'Entraînement s':v['entrainement_s'],'Inférence test s':v['test']['inference_s']})
    md=['# Rapport technique - Rahil Msouhli - Version causale v2',
        'Projet 31 - Master 2 Data Science - avec Zineb. Mise à jour du 1er décembre 2026, branche codex/nettoyage-causal. Données UCI Beijing 2013-2017 historiques et rejouées, 12 stations officielles réelles et 4 capteurs bas coût simulés.',
        '## 1. Périmètre et conservation',
        'La partie Rahil est intégrée au système existant, sans réécriture du Superviseur ni du code des agents. La correction du nettoyage, la régénération des données, des modèles et des expériences ont été explicitement autorisées. La livraison précédente est sauvegardée dans livrables/projet31_rahil_avant_correction_20261201.zip. Les résultats initiaux sont conservés dans resultats/historique/.',
        '## 2. Nettoyage causal et données',
        '420 768 observations, 12 fois 35 064 heures. Les 12 CSV bruts UCI sont conservés et identifiés par SHA256. Le pipeline n’utilise que le passé et les autres stations à t : médiane des six heures strictement précédentes pour les pics isolés, durée de blocage déjà écoulée, rapport spatial sur 30 jours strictement passés, estimation spatiale puis dernière valeur connue. Les températures et points de rosée négatifs sont conservés avec une correction spatiale additive. Une estimation hors plage fixe est rejetée plutôt que bornée à partir du futur.',
        'Les colonnes et leur ordre, le split, le seuil 75 et le code de simulation (graine 42) sont inchangés. pm25_flag signifie désormais : 0 mesuré, 1 spatial, 2 dernière valeur connue. Le vérificateur passe entièrement. Des tests sur données réelles comparent le nettoyage tronqué au nettoyage complet et perturbent le futur : le passé est identique. Les détails et la comparaison appariée de complétion figurent dans le rapport qualité et CORRECTION_NETTOYAGE_CAUSAL.md.',
        '## 3. EDA et variables',
        'Les cinq notebooks exécutés couvrent structure, qualité, distributions, évolution temporelle, stations, cycles horaires/mensuels/saisonniers, pics, corrélations météo, feature engineering, prévision et SHAP. Toutes les interprétations distinguent association prédictive et causalité physique.',
        'Le même module construit PM2.5 courant, retards 1/24/48 h par station, moyenne et écart-type sur 24 h jusqu’à t inclus, heure/jour/mois bruts et cycliques, météo observée à t, direction du vent cyclique, coordonnées, zone et station encodée. pm25_raw, pm25_flag, pm25_24h_mean et peak ne sont jamais des entrées. L’inférence filtre le futur, limite la fenêtre à 72 h et exige les 12 stations et au moins 49 observations par station.',
        '## 4. E2 - Protocole et résultats',
        'Ajustement jusqu’à novembre 2015, sélection décembre 2015-janvier 2016, calibration des intervalles février 2016, test mars 2016-février 2017. Une purge de 48 h empêche les cibles de franchir les frontières. Les mêmes origines sont évaluées pour tous les candidats et horizons. Effectifs : '+str(e2['protocole']['n'])+'.',
        'Persistance : pm25(t). XGBoost : 450 arbres, profondeur 6, régularisation, graines fixes, modèle par horizon. Prophet : modèle direct par station et horizon, ds=t, y=pm25(t+h), régresseurs disponibles à t, tendance plate et saisonnalités. Aucune météo future. Les modèles sont sélectionnés par MAE de validation, sans réentraînement ultérieur pour garder la calibration indépendante. LSTM facultatif non réalisé.',table(rows)]
    for h,name in e2['selection'].items():
        v=e2['modeles'][name][h]['test'];iv=e2['intervalles'][h]
        md.append(f'+{h} h : {name} retenu, MAE {v["MAE"]:.4f}, RMSE {v["RMSE"]:.4f} µg/m³, R² {v["R2"]:.4f}. Cibles mesurées seules : n={v["cibles_mesurees"]["n"]}, MAE {v["cibles_mesurees"]["MAE"]:.4f}. Historique PM2.5 et cible tous mesurés : n={v["historique_pm25_et_cible_mesures"]["n"]}, MAE {v["historique_pm25_et_cible_mesures"]["MAE"]:.4f}.')
        md.append(f'Intervalle nominal 90 % : quantile fini des résidus absolus de février, rayon {iv["rayon"]:.4f} µg/m³, couverture test {iv["couverture_test"]:.2%}, largeur moyenne {iv["largeur_moyenne_test"]:.2f}. La dépendance temporelle et la dérive excluent une garantie d’échangeabilité; la couverture est empirique.')
    md.extend(['## 5. Comparaison avant/après sur mesures communes',
        'Les mêmes cibles réellement mesurées dans les deux versions sont utilisées, sans changer les partitions ou les hyperparamètres. Les intervalles du delta de MAE utilisent 2000 rééchantillonnages de blocs hebdomadaires, graine 42. Les résultats détaillés et la distinction entre coût de complétion et performance de prévision figurent dans le rapport de correction.'])
    if (ROOT/'resultats/comparaison_correction_causale.json').exists():
        comp=load('resultats/comparaison_correction_causale.json')
        for h,v in comp['horizons'].items():
            q=v['mesures_communes_modele_retenu']
            md.append(f'+{h} h, n={q["causal"]["n"]} : MAE avant {q["avant"]["MAE"]:.5f}, après {q["causal"]["MAE"]:.5f}; delta {q["delta_MAE"]:+.5f} µg/m³; intervalle 95 % {q["IC95_delta_MAE_bootstrap_semaines"]}.')
    md.extend(['## 6. E3 - Pics horaires et diagnostic journalier',
        'Le contrat impose peak=int(pm25_pred>75) : concentration horaire. Le rapport qualité utilise la moyenne glissante 24 h >75. E3 sépare la classification horaire et un diagnostic proxy confrontant cette décision horaire à la classe journalière réelle. Ce proxy ne constitue pas un modèle de moyenne journalière. Le niveau de ville est déterminé par la médiane à +24 h dans les règles inchangées.'])
    for h,name in e2['selection'].items():
        v=e3['horizons'][h][name]['horaire']
        md.append(f'+{h} h : précision {v["precision"]:.4f}, rappel {v["recall"]:.4f}, F1 {v["F1"]:.4f}; FP {v["faux_positifs"]}, FN {v["faux_negatifs"]}. Matrice [[TN,FP],[FN,TP]] : {v["matrice"]}.')
    md.extend(['## 7. Explicabilité SHAP',
        'XGBoost est expliqué par TreeExplainer sur 600 cas test; Prophet retenu est expliqué aux deux horizons par sa décomposition linéaire exacte en régresseurs standardisés et bases de Fourier. LinearExplainer utilise 100 cas du fit par station et 50 cas test par station, soit 600 par horizon. La reconstruction de la prévision est vérifiée à 1e-6. Summary, Bar et Waterfall faible/typique/élevé sont fournis. Les valeurs à gauche des Waterfall Prophet sont standardisées; les contributions sont en µg/m³.',
        'Les explications portent sur la sortie avant borne [0,1000]. Les variables sont corrélées; le fond et l’hypothèse interventionnelle influencent les contributions. Les bases et coefficients sont spécifiques aux stations. Importance prédictive ne signifie pas causalité.',
        '## 8. Agents, LLM et dashboard',
        'Le code des agents et du Superviseur est inchangé. Le Prévisionniste charge les nouveaux modèles, transformations, métadonnées et quantiles, et produit 24 lignes conformes. Le Recommandeur utilise resume_previsions, un JSON LLM Ollama local et un secours déterministe explicitement identifié. Il transmet les rejets du Critique, incrémente les versions et conserve l’injection de démonstration. Groq reste bloqué sans opt-in de dépenses; aucun appel payant n’a été réalisé.',
        'Le dashboard existant conserve les scénarios, carte, capteurs, journal, graphe et validation humaine. Il affiche horizons/stations, historique, intervalles, comparaison des modèles, E2/E3/E4, SHAP et résultats actuels/historiques clairement distingués. Seuls les conseils effectivement validés sont affichés comme publiés. La validation manuelle est active par défaut; les simulations d’approbation des tests et les accords automatiques de E5 sont explicitement signalés.',
        '## 9. Calibration, E4 et E5',
        'Le script original de calibration a été exécuté sur les données causales. models/calibrateur_provenance.json lie par SHA256 le modèle, les données et le script, et décrit le filtre split=train ainsi que les dates de validation/réentraînement. Les observations de test ne sont pas utilisées pour l’ajustement. Les résultats E1 et E5 initiaux restent archivés.',
        'E4 substitue hors ligne la série PM2.5 de quatre stations par les mesures brutes ou calibrées des capteurs simulés. Les variables PM2.5 sont recalculées; météo et cibles restent officielles. Les pertes courtes sont reportées au plus 3 h; les autres origines sont retirées conjointement. Le transfert de distribution est une limite. L’interface fenetre_ref reste inchangée; une extension en ligne exige une validation commune.'])
    md.append(table([{'Source':s,'Horizon':h,**{k:v[k] for k in ['n','MAE','RMSE','R2']}} for s,hs in e4['resultats'].items() for h,v in hs.items()]))
    if (ROOT/'resultats/E5_boucles_rahil.json').exists():
        e5=load('resultats/E5_boucles_rahil.json')
        md.append('E5 : '+e5['periode']+'. '+e5['version']+'. Les conseils sont déterministes pour isoler le contrôle des boucles; le LLM réel est testé séparément.')
        md.append(table([{'Configuration':k,**{n:v[n] for n in ['cycles','conseils_faux_publies','redactions_par_cycle']}} for k,v in e5['resultats'].items()]))
    md.extend(['## 10. Validation et limites restantes',
        'Les tests contrôlent la causalité du nettoyage, les valeurs météo négatives, les divisions par zéro, les valeurs initiales inconnues, la détection de blocage après durée écoulée, la parité de l’évaluateur exact Prophet avec Prophet.predict, les interfaces, les partitions, les prévisions et le dashboard. Les tests JSON utilisent de faux serveurs; le journal llm_reel_rahil.json prouve séparément une génération réelle avec rejet et correction.',
        'Les journaux .audit/correction_20261201/ et resultats/tests_rahil.xml constituent les preuves d’exécution. Les empreintes de tous les fichiers protégés sont vérifiées. Les avertissements de dépréciation de bibliothèques ne sont pas assimilés à des échecs.',
        'Limites : capteurs simulés; complétion imparfaite; disponibilité météo à t supposée sans délais; un seul découpage train/test historique; intervalles larges dépendants de février; erreurs lors des pics; LSTM facultatif non réalisé; petit LLM local sans validation linguistique exhaustive; E4 en ligne non appliquée. Les durées de E5 mesurées sous charge concurrente sont indicatives et ne constituent pas un benchmark de latence.',
        '## Références',
        'UCI Beijing : https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data\nProphet : https://facebook.github.io/prophet/docs/seasonality%2C_holiday_effects%2C_and_regressors.html\nSHAP LinearExplainer : https://shap.readthedocs.io/en/stable/generated/shap.LinearExplainer.html\nValidation chronologique : https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html'])
    suites=ET.parse(ROOT/'resultats/tests_rahil.xml').getroot().findall('testsuite')
    counts={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ['tests','failures','errors','skipped']}
    md.insert(md.index('## 10. Validation et limites restantes')+1,
              f'Suite globale exécutée : {counts["tests"]} tests, {counts["failures"]} échec, {counts["errors"]} erreur, {counts["skipped"]} ignoré. Résultats machine : resultats/tests_rahil.xml.')
    return '\n\n'.join(md)+'\n'


if __name__=='__main__':
    quality_figures();quality_report()
    if (ROOT/'resultats/comparaison_correction_causale.json').exists():
        correction_report()
