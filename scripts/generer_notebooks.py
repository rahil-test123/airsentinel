"""Génère et exécute les cinq notebooks dans le venv courant."""
import argparse
from pathlib import Path
import sys
import nbformat as nbf
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
INIT='''from pathlib import Path
import os, sys, json
root = Path.cwd()
if root.name == 'notebooks':
    root = root.parent
os.chdir(root)
sys.path.insert(0, str(root))
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image
pd.set_option('display.max_columns', 20)
def show(name):
    display(Image(filename='figures/forecast_'+name+'.png'))
'''


def build(name,cells):
    nb=nbf.v4.new_notebook()
    nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
    nb.metadata.language_info={'name':'python','version':sys.version.split()[0]}
    nb.cells=[nbf.v4.new_markdown_cell(c) if kind=='md' else nbf.v4.new_code_cell(c) for kind,c in cells]
    path=ROOT/'notebooks'/name
    path.parent.mkdir(exist_ok=True)
    nbf.write(nb,path)
    return path


def notebooks():
    paths=[]
    paths.append(build('01_EDA.ipynb',[
        ('md','# Analyse exploratoire des données de Pékin\nRahil Msouhli — Projet 31. Données historiques locales UTC+8. Les douze stations sont réelles; les cinq capteurs bas coût sont simulés (simulation v3). Données régénérées avec le nettoyage causal v2; ce notebook ne réécrit pas les données.'),
        ('code',INIT),
        ('md','## Structure et qualité\nContrôler l’intégrité et distinguer une mesure d’une valeur complétée. La complétude du fichier nettoyé ne signifie pas que toutes les valeurs ont été mesurées.'),
        ('code',"d=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])\nd['season']=d.timestamp.dt.month.map({12:'Hiver',1:'Hiver',2:'Hiver',3:'Printemps',4:'Printemps',5:'Printemps',6:'Été',7:'Été',8:'Été',9:'Automne',10:'Automne',11:'Automne'})\nprint('Dimensions :',d.shape)\ndisplay(d.dtypes.to_frame('type')); display(d.head())\nprint('Doublons :',d.duplicated(['station','timestamp']).sum())\nprint('Période :',d.timestamp.min(),d.timestamp.max())\ndisplay(d.isna().sum().to_frame('manquants')); display(d.groupby('station').size().to_frame('heures'))\ndisplay(d.pm25_flag.value_counts(normalize=True).sort_index().mul(100).to_frame('pourcentage'))"),
        ('md','## Statistiques, distribution et évolution temporelle'),
        ('code',"display(d.describe().T)\nfrom forecasting.analysis import eda_figures\neda_figures(d)\nshow('eda_distribution'); show('eda_temps')\ndisplay(Markdown(f'La moyenne horaire est **{d.pm25.mean():.1f} µg/m³**, contre une médiane de **{d.pm25.median():.1f} µg/m³**. Le quantile 95 % vaut **{d.pm25.quantile(.95):.1f} µg/m³** : la queue droite motive une analyse séparée des erreurs lors des épisodes élevés.'))"),
        ('md','## Douze stations et cycles\nLes agrégats ci-dessous sont descriptifs. Ils mêlent effets de saison, de météo, de trafic et de localisation; ils ne permettent pas d’attribuer une cause.'),
        ('code',"show('eda_stations'); show('eda_cycles')\ndisplay(d.groupby('station').pm25.agg(['mean','median','std','max']).round(2))\ndisplay(d.groupby('season').pm25.agg(['mean','median']).round(2))\ns=d.groupby('season').pm25.mean()\ndisplay(Markdown(f'La saison de concentration moyenne maximale est **{s.idxmax()}** ({s.max():.1f} µg/m³), et la minimale **{s.idxmin()}** ({s.min():.1f} µg/m³). Cette comparaison ne corrige pas la météorologie.'))"),
        ('md','## Pics et corrélations météorologiques\nDeux cibles distinctes : dépassement horaire de 75 et dépassement de 75 par la moyenne glissante sur 24 h. Un seuil journalier ne transforme pas une prévision horaire en exposition quotidienne.'),
        ('code',"show('eda_pics'); show('eda_correlations')\nprint('Dépassement horaire >75 :',d.pm25.gt(75).mean())\nprint('Pic du rapport (moyenne24 >75) :',d.peak.mean())\ncols=['temperature','humidity','dewpoint','pressure','rain','wind_speed']\ndisplay(d[['pm25']+cols].corr()['pm25'].drop('pm25').sort_values().to_frame('corrélation'))\ndisplay(d.nlargest(12,'pm25')[['timestamp','station','pm25','pm25_flag','pm25_24h_mean']])"),
        ('md','## Limites scientifiques\nLe nettoyage causal v2 utilise uniquement les observations aux heures <=t. Les tests de préfixe et de perturbation future sont enregistrés dans resultats/audit_nettoyage_causal.json. Codes PM2.5 : 0 mesuré, 1 estimation spatiale à t, 2 dernière valeur connue. La complétion reste imparfaite; les analyses sur cibles mesurées et historiques PM2.5 mesurés restent utiles. Les hypothèses de disponibilité à t ne modélisent pas les délais réels de transmission.')]))
    paths.append(build('02_Feature_Engineering.ipynb',[
        ('md','# Feature Engineering causal au niveau des variables\nUn même module `forecasting/features.py` est utilisé pour l’apprentissage et l’inférence. Le nettoyage amont a également été corrigé et testé par comparaison de préfixes.'),('code',INIT),
        ('code',"from forecasting.features import supervised,partitions,latest,FORBIDDEN\nd0=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])\nstations=sorted(d0.station.unique())\nd,x=supervised(d0,stations)\nmasks=partitions(d)\ndisplay(x.head(52).tail());print('Variables :',x.columns.tolist())\nassert not FORBIDDEN.intersection(x.columns)\ndisplay(x.isna().sum().to_frame('manquants avant retrait des premières heures'))"),
        ('md','## Construction des variables\nPM2.5 courant et retards 1/24/48 h calculés par station après tri; moyenne et écart-type sur les 24 observations jusqu’à t inclus. Heure/jour/mois bruts et cycliques; météo observée à t; direction du vent cyclique; station encodée en indicatrices et coordonnées. Les cibles sont pm25(t+24) et pm25(t+48).\n\n**Variables étendues** (`variables_etendues`) : pollution régionale à t, variations récentes, extrêmes sur 24 h, tendances météo, vent u/v, pluie cumulée, autres polluants.\n\n**Météo prévue** (`features_meteo`) : prévision émise à t pour l’heure cible et moyennes sur la fenêtre. En rejeu historique, elle est simulée (observation future + erreur réaliste, `forecasting/meteo_prevue.py`) ; le modèle ne voit jamais la météo réelle future.'),
        ('code',"from forecasting.features import features_meteo\nfrom forecasting import meteo_prevue\nprev=meteo_prevue.charger()\nxm=features_meteo(d,x,meteo_prevue.pour_horizon(prev,24))\nprint(len(xm.columns),'variables pour le modèle avec météo prévue à +24 h')\ndisplay(pd.Series([c for c in xm.columns if c not in x.columns]).to_frame('variables ajoutées'))\ndisplay(pd.Series(meteo_prevue.parametres()).to_frame('paramètres de l’erreur simulée'))"),
        ('code',"from forecasting.protocole import masques_plis,masque_final\ndisplay(d[['timestamp','station','pm25','y_24','y_48','target_time_48']].iloc[60:65])\nvalide=d.complete & xm.notna().all(axis=1)\nsummary=[]\nfor nom,fit,ev in masques_plis(d,valide):\n    assert d.loc[fit,'target_time_48'].max() < d.loc[ev,'timestamp'].min()\n    summary.append({'pli':nom,'apprentissage':int(fit.sum()),'évaluation':int(ev.sum()),'début':d.loc[ev,'timestamp'].min(),'fin':d.loc[ev,'timestamp'].max()})\ndisplay(pd.DataFrame(summary))\nfinal=masque_final(d,valide)\nassert d.loc[final,'target_time_48'].max() < pd.Timestamp('2016-03-01')\nassert d.loc[masks['test'],'target_split_48'].eq('test').all()\nprint('Ré-entraînement final :',int(final.sum()),'origines ; test :',int(masks['test'].sum()))"),
        ('md','## Parité entraînement / inférence et historique borné\nL’agent accepte au maximum les dernières 72 h, filtre explicitement le futur et exige les douze stations à t. Les calculs n’ont besoin que de 49 observations par station.'),
        ('code',"h=pd.Timestamp('2016-04-10 12:00')\nwindow=d0.loc[d0.timestamp.between(h-pd.Timedelta(hours=71),h)]\nmeta,online=latest(window,h,stations,list(x))\noffline=x.loc[d.timestamp.eq(h)].reset_index(drop=True)\nnp.testing.assert_allclose(online.reset_index(drop=True),offline,rtol=1e-6)\nprint('Parité numérique vérifiée pour',len(meta),'stations et',len(online.columns),'variables.')\ndisplay(online.corrwith(meta.pm25).dropna().sort_values().to_frame('association avec PM2.5 courant'))"),
        ('md','## Prévention des fuites\nChaque pli saisonnier est appris sur les origines dont la cible à +48 h précède le début du pli : aucune cible ne traverse une frontière. Les erreurs des cinq plis, toutes hors entraînement, servent à choisir le modèle et à régler les intervalles. Le modèle retenu est ensuite ré-entraîné sur toutes les origines dont la cible précède mars 2016, puis évalué une seule fois sur le test. Le nettoyage météo est également causal.')]))
    paths.append(build('03_Forecasting_Models.ipynb',[
        ('md','# E2 — Comparaison des modèles de prévision\nPersistance, XGBoost, Prophet direct et XGBoost avec météo prévue. Sélection sur la MAE moyenne de cinq saisons, ré-entraînement final, test unique. Pour refaire l’apprentissage complet, passer `RETRAIN=True` ou lancer `entrainer_previsionniste.py`.'),('code',INIT),
        ('code',"RETRAIN=False\nif RETRAIN or not Path('models/previsionniste.joblib').exists():\n    from entrainer_previsionniste import run\n    run()\ne2=json.loads(Path('resultats/E2_prevision.json').read_text(encoding='utf-8'))\ndisplay(e2['protocole'])\nrecords=[]\nfor name,hs in e2['modeles'].items():\n    for h,results in hs.items():\n        for part in ['selection','test']:\n            m=results[part]\n            records.append({'modèle':name,'horizon':h,'partition':'5 saisons (hors entraînement)' if part=='selection' else 'test',**{k:m.get(k) for k in ['n','MAE','RMSE','R2','biais']},'MAE moyenne des saisons':m.get('MAE_moyenne_saisons'),'entraînement_s':results['entrainement_s']})\nscores=pd.DataFrame(records)\ndisplay(scores.round(4))"),
        ('md','## Protocole\nPour chaque station et horizon, Prophet apprend directement y(t+h) avec ds=t et les régresseurs observables à t (tendance plate, saisonnalités journalière, hebdomadaire et annuelle). XGBoost utilise toutes les variables de base. XGBoost avec météo prévue ajoute les variables étendues et la prévision météo de l’heure cible. Les hyperparamètres sont fixés avant test ; le modèle retenu pour chaque horizon est celui dont la MAE moyenne sur les cinq saisons est la plus faible.'),
        ('code',"display(pd.DataFrame({n:{h:v[h]['selection']['MAE_moyenne_saisons'] for h in v} for n,v in e2['modeles'].items()}).T.round(2).rename_axis('MAE moyenne 5 saisons'))\nfor h in ['24','48']:\n    display(pd.DataFrame({n:{p:m['MAE'] for p,m in v[h]['plis'].items()} for n,v in e2['modeles'].items()}).round(2).rename_axis(f'MAE par saison, +{h} h'))"),
        ('code',"from forecasting.analysis import forecast_figures\nforecast_figures()\nshow('e2_comparaison');show('e2_serie_24');show('e2_serie_48');show('e2_stations');show('e2_erreurs')\nprint('Modèles retenus :',e2['selection'])"),
        ('md','## Incertitude empirique et couverture\nIntervalles conformes par classe de niveau prévu (trois classes) : pour chaque classe, quantile à rang fini des erreurs absolues hors entraînement des cinq saisons, nominal 90 %, bornés à [0,1000]. La dépendance temporelle interdit de revendiquer automatiquement la garantie conforme échangeable.'),
        ('code',"display(pd.DataFrame(e2['intervalles']).T)\nfor h,name in e2['selection'].items():\n    m=e2['modeles'][name][h]['test']\n    display(Markdown(f'À **+{h} h**, **{name}** obtient une MAE de **{m[\"MAE\"]:.2f}**, un RMSE de **{m[\"RMSE\"]:.2f} µg/m³** et R² = **{m[\"R2\"]:.3f}** sur **{m[\"n\"]:,}** observations. Couverture empirique : **{e2[\"intervalles\"][h][\"couverture_test\"]:.1%}**.'))\n    display(pd.DataFrame(m['par_station']).T.round(3))"),
        ('md','## Sensibilité aux valeurs complétées\nComparer toutes les cibles, les cibles réellement mesurées (flag=0), puis les cibles et les 49 heures de PM2.5 historique réellement mesurées. Une différence de score peut aussi venir d’une sélection différente des épisodes. La comparaison avant/après utilise donc aussi les mêmes cibles réellement mesurées dans les deux versions.'),
        ('code',"s=[]\nfor name,hs in e2['modeles'].items():\n    for h,m in hs.items():\n        for key in ['cibles_mesurees','historique_pm25_et_cible_mesures']:\n            s.append({'modele':name,'horizon':h,'filtre':key,**m['test'][key]})\ndisplay(pd.DataFrame(s).round(4))"),
        ('md','## Robustesse à la météo prévue et modèle de secours\nLe modèle retenu dépend d’une prévision météo simulée. On le teste avec une météo parfaite et avec une erreur doublée. Le modèle de secours (XGBoost sans météo prévue) est utilisé si la prévision météo manque à l’heure du cycle.'),
        ('code',"r=e2['robustesse_meteo']\ndisplay(pd.DataFrame({k:{h:v[h]['MAE'] for h in ['24','48']} for k,v in r.items() if k.startswith('facteur')}).round(2).rename_axis('MAE test'))\ndisplay(pd.DataFrame(e2['secours_sans_meteo']['horizons']).T[['MAE','R2','couverture_test','largeur_moyenne_test']])"),
        ('md','## Discussion\nLa performance est mesurée dans un rejeu historique. La météo prévue y est simulée : la qualité réelle d’Open-Meteo sur cette période n’est pas connue. Les erreurs lors des pics restent importantes et les intervalles larges. Le bonus LSTM n’est pas réalisé. Sources : [Prophet et régresseurs](https://facebook.github.io/prophet/docs/seasonality%2C_holiday_effects%2C_and_regressors.html), [validation chronologique et gap](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).')]))
    paths.append(build('04_Peak_Detection.ipynb',[
        ('md','# E3 — Détection des pics\nLe contrat impose `peak=int(pm25_pred>75)`; le rapport qualité utilise une moyenne glissante sur 24 h supérieure à 75. Les deux définitions restent séparées. La qualité est mesurée avec l’exactitude équilibrée, le MCC et l’aire ROC, comparés à une règle « toujours dépassement » (MCC = 0).'),('code',INIT),
        ('code',"e3=json.loads(Path('resultats/E3_detection_pics.json').read_text(encoding='utf-8'))\ndisplay(Markdown(e3['mesures']))\nrows=[]\nfor h,models in e3['horizons'].items():\n    for model,defs in models.items():\n        for definition,values in defs.items():\n            rows.append({'horizon':h,'modèle':model,'définition':definition,**{k:v for k,v in values.items() if k not in ['matrice','ordre_matrice']}})\ndisplay(pd.DataFrame(rows).round(4));show('e3_confusion')"),
        ('md','## Faux positifs et faux négatifs\nUn faux négatif est un dépassement horaire réel qui n’est pas annoncé. Un faux positif est une alerte horaire qui ne se réalise pas. Examiner les dates et stations plutôt que de réduire l’analyse à un seul F1.'),
        ('code',"errors=pd.read_csv('outputs/forecasting/erreurs_pics.csv',parse_dates=['emise_a','cible'])\ndisplay(errors.groupby(['horizon_h','type_erreur']).size().to_frame('effectif'))\ndisplay(errors.nlargest(15,'reel'))\ndisplay(errors.groupby(['station','horizon_h','type_erreur']).size().unstack(fill_value=0))"),
        ('md','## Portée de la comparaison journalière\nLe score `journalier_proxy` confronte la décision horaire du modèle à la classe de la moyenne réelle sur 24 h terminant à la cible. Il décrit le désaccord entre deux définitions, sans prétendre entraîner ou valider une prévision de moyenne journalière. Pour cette dernière il faudrait une cible dédiée ou les 24 valeurs futures horaires. Le seuil n’est pas optimisé sur le test.')]))
    paths.append(build('05_SHAP_Explainability.ipynb',[
        ('md','# Explicabilité SHAP\nInterprétation du modèle retenu (XGBoost avec météo prévue) à +24 et +48 h, puis des candidats XGBoost sans météo et Prophet. Échantillons test fixés par graine 31. Les explications portent sur les sorties avant la borne opérationnelle [0,1000].'),('code',INIT),
        ('md','## Modèle retenu : XGBoost avec météo prévue'),
        ('code',"from forecasting.analysis import meteo_shap_figures\nmeteo_report=meteo_shap_figures()\nfor h,values in meteo_report.items():\n    show(f'shap_meteo_{h}_summary');show(f'shap_meteo_{h}_bar')\n    for case in ['faible','typique','eleve']:\n        show(f'shap_meteo_{h}_waterfall_{case}')\n    display(pd.Series(values['top_variables']).to_frame('moyenne |SHAP|'))\n    display(Markdown('Variables dominantes à +'+h+' h : **'+', '.join(list(values['top_variables'])[:5])+'**. Préfixe prev_ : prévision météo pour l’heure cible ; prev_moy_ : moyenne prévue sur la fenêtre.'))"),
        ('md','## Candidat XGBoost sans météo prévue'),
        ('code',"from forecasting.analysis import shap_figures\nimportance,examples=shap_figures()\ndisplay(importance.head(20).to_frame('moyenne |SHAP|'))\nshow('shap_summary');show('shap_bar')"),
        ('md','## Explications locales\nUne contribution positive augmente la prévision par rapport à la valeur de base; une contribution négative la réduit. Les cas faible, médian et élevé sont sélectionnés par prévision dans l’échantillon et ne constituent pas une estimation de performance.'),
        ('code',"for case in ['faible','typique','eleve']:\n    show('shap_waterfall_'+case)\ndisplay(pd.DataFrame(examples))\ndisplay(Markdown('Les variables dominantes de cet échantillon sont **'+', '.join(importance.head(5).index)+'**. Leur importance dépend de la période, du modèle et des corrélations entre entrées.'))"),
        ('md','## Candidat Prophet\nLes modèles Prophet entraînés sont plats et additifs. Leur sortie est exactement une constante plus une combinaison linéaire des bases de Fourier et des régresseurs standardisés. LinearExplainer donne leurs contributions exactes par rapport à 100 observations d’apprentissage par station. La reconstruction est vérifiée numériquement à 1e-6, sans modèle de substitution. 50 observations test par station donnent 600 cas par horizon. Les effets station sont incorporés dans les bases et coefficients spécifiques, pas dans une contribution de station commune.'),
        ('md','Les valeurs à gauche des Waterfall Prophet sont les entrées standardisées du modèle ou ses bases de Fourier, pas toutes des concentrations en µg/m³. Les contributions SHAP et la sortie sont en µg/m³.'),
        ('code',"from forecasting.analysis import prophet_shap_figures\nprophet_report=prophet_shap_figures()\nfor h,values in prophet_report.items():\n    show(f'shap_prophet_{h}_summary');show(f'shap_prophet_{h}_bar')\n    for case in ['faible','typique','eleve']:\n        show(f'shap_prophet_{h}_waterfall_{case}')\n    display(pd.DataFrame(values['exemples']))\n    display(Markdown('Variables dominantes pour Prophet +'+h+' h : **'+', '.join(list(values['top_variables'])[:5])+'**.'))"),
        ('md','## Pollution élevée : interprétation et prudence\nComparer les contributions des retards, de la concentration courante, de l’humidité et du vent dans le cas élevé. L’attribution SHAP ne démontre aucun mécanisme physique ni effet causal : les concentrations passées et la météo sont corrélées. Le mode TreeExplainer utilise les chemins de l’arbre; les contributions peuvent se répartir entre variables redondantes. Le SHAP linéaire Prophet utilise une hypothèse interventionnelle sur ses variables transformées. Les bases de Fourier sont corrélées et leur importance individuelle doit être interprétée avec prudence. [TreeExplainer](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html), [LinearExplainer](https://shap.readthedocs.io/en/stable/generated/shap.LinearExplainer.html).')]))
    return paths


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--generate-only',action='store_true');parser.add_argument('--kernel',default='python3');a=parser.parse_args()
    for path in notebooks():
        if a.generate_only:
            continue
        print('Exécution',path.name,flush=True)
        nb=nbf.read(path,as_version=4)
        client=NotebookClient(nb,timeout=1800,kernel_name=a.kernel,resources={'metadata':{'path':str(ROOT)}})
        try:
            client.execute()
        finally:
            nbf.write(nb,path)


if __name__=='__main__':
    main()
