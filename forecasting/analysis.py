"""Figures et explications des expériences, sans altérer les données source."""
import json
from pathlib import Path
import joblib
from forecasting.stockage import charger
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from forecasting.features import build_features

plt.rcParams.update({'figure.dpi':130,'font.family':'DejaVu Sans','axes.spines.top':False,
    'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15,'axes.titleweight':'bold',
    'axes.prop_cycle':plt.cycler(color=['#5457D6','#0F9A85','#E2603A','#B4235A'])})


def finish(name):
    Path('figures').mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig('figures/forecast_'+name+'.png',bbox_inches='tight')
    plt.close()


def finish_waterfall(name):
    # Les valeurs de petites contributions négatives ne doivent pas recouvrir les noms.
    fig=plt.gcf();fig.set_size_inches(12,8)
    lo,hi=fig.axes[0].get_xlim();span=hi-lo
    for ax in fig.axes:
        ax.set_xlim(lo-.30*span,hi+.08*span)
    finish(name)


def eda_figures(d):
    fig,axes = plt.subplots(1,2,figsize=(12,4))
    axes[0].hist(d.pm25,bins=70,color='#5457D6'); axes[0].set(xlabel='PM2.5 (µg/m³)',ylabel='Observations',title='Distribution des concentrations horaires')
    axes[1].hist(np.log1p(d.pm25),bins=60,color='#0F9A85');axes[1].set(xlabel='log(1 + PM2.5)',title='Asymétrie et valeurs élevées')
    finish('eda_distribution')
    monthly = d.groupby(pd.Grouper(key='timestamp',freq='MS')).pm25.agg(['mean','median'])
    monthly.plot(figsize=(12,4),title='Pékin : évolution mensuelle (12 stations)',ylabel='PM2.5 (µg/m³)',xlabel='Date locale UTC+8')
    finish('eda_temps')
    order = d.groupby('station').pm25.median().sort_values().index
    fig,ax=plt.subplots(figsize=(12,5))
    ax.boxplot([d.loc[d.station.eq(s),'pm25'] for s in order],tick_labels=order,showfliers=False)
    ax.tick_params(axis='x',rotation=35);ax.set(ylabel='PM2.5 (µg/m³)',title='Comparaison des douze stations officielles')
    finish('eda_stations')
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,col,title in zip(axes,['hour','month','season'],['Cycle horaire','Cycle mensuel','Cycle saisonnier']):
        d.groupby(col).pm25.mean().plot(kind='bar',ax=ax,color='#5457D6',rot=30)
        ax.set(title=title,ylabel='PM2.5 moyen (µg/m³)',xlabel=col)
    finish('eda_cycles')
    cols=['pm25','temperature','humidity','dewpoint','pressure','rain','wind_speed']
    corr=d[cols].corr()
    fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r')
    ax.set_xticks(range(len(cols)),cols,rotation=40,ha='right');ax.set_yticks(range(len(cols)),cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8)
    ax.grid(False);fig.colorbar(im,ax=ax);ax.set_title('Corrélations : associations, sans interprétation causale')
    finish('eda_correlations')
    daily=d.groupby(pd.Grouper(key='timestamp',freq='D')).pm25.median()
    fig,ax=plt.subplots(figsize=(12,4));ax.plot(daily.index,daily,lw=.8)
    ax.axhline(75,color='#E2603A',ls='--',label='Seuil 75');ax.legend()
    ax.set(title='Épisodes élevés : médiane quotidienne descriptive',ylabel='PM2.5 (µg/m³)')
    finish('eda_pics')


def forecast_figures():
    d=pd.read_csv('outputs/forecasting/predictions_test.csv',parse_dates=['emise_a','cible'])
    e2=json.loads(Path('resultats/E2_prevision.json').read_text(encoding='utf-8'))
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,h in zip(axes,[24,48]):
        names=list(e2['modeles'])
        couleurs=['#5457D6' if e2['selection'][str(h)]==n else '#B8BDCB' for n in names]
        etiquettes=[{'Persistence':'Persistance','XGBoost':'XGBoost','Prophet':'Prophet','XGBoost_meteo':'XGBoost\n+ météo prévue'}.get(n,n) for n in names]
        valeurs=[e2['modeles'][n][str(h)]['test']['MAE'] for n in names]
        ax.bar(etiquettes,valeurs,color=couleurs)
        for i,v in enumerate(valeurs):
            ax.text(i,v+.8,f'{v:.1f}',ha='center',fontsize=9)
        ax.set(title=f'+{h} h · MAE sur le test (bleu : modèle retenu)',ylabel='MAE (µg/m³)')
    finish('e2_comparaison')
    for h in [24,48]:
        g=d.loc[d.horizon_h.eq(h)&d.station.eq('Dongsi')&d.emise_a.between('2016-12-01','2016-12-15')]
        fig,ax=plt.subplots(figsize=(12,4));ax.plot(g.cible,g.reel,label='Mesure à la cible',lw=1.2)
        ax.plot(g.cible,g.pm25_pred,label='Prévision sélectionnée',lw=1.2)
        ax.fill_between(g.cible,g.pm25_low,g.pm25_high,alpha=.16,label='Intervalle nominal 90 %')
        ax.set(title=f'Dongsi : +{h} h, décembre 2016',ylabel='PM2.5 (µg/m³)',xlabel='Date cible (UTC+8)');ax.legend()
        finish(f'e2_serie_{h}')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,(h,g) in zip(axes,d.groupby('horizon_h')):
        err=g.pm25_pred-g.reel;ax.hist(err,bins=70,alpha=.8)
        ax.axvline(0,color='#E2603A');ax.set(title=f'Erreurs à +{h} h',xlabel='Prévision - réel (µg/m³)',ylabel='Effectif')
    finish('e2_erreurs')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,(h,g) in zip(axes,d.groupby('horizon_h')):
        mae=(g.pm25_pred-g.reel).abs().groupby(g.station).mean().sort_values()
        ax.barh(mae.index,mae);ax.set(title=f'MAE par station +{h} h',xlabel='MAE (µg/m³)')
    finish('e2_stations')
    e3=json.loads(Path('resultats/E3_detection_pics.json').read_text(encoding='utf-8'))
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,h in zip(axes,[24,48]):
        name=e2['selection'][str(h)];m=np.array(e3['horizons'][str(h)][name]['horaire']['matrice'])
        ax.imshow(m,cmap='Purples');ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(m[i,j]),ha='center',va='center',color='white' if m[i,j]>m.max()/2 else 'black')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['sans pic','pic'],yticklabels=['sans pic','pic'],
               xlabel='Prédit',ylabel='Réel',title=f'{name} +{h} h : seuil horaire')
    finish('e3_confusion')


def shap_figures():
    import shap
    bundle=charger('models/previsionniste.joblib')
    models=charger('models/xgboost.joblib')
    raw=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])
    d,x=build_features(raw,bundle['stations'])
    mask=d.split.eq('test') & x.notna().all(axis=1)
    idx=d.loc[mask].sample(n=600,random_state=31).index
    explanation=shap.TreeExplainer(models[24])(x.loc[idx])
    shap.summary_plot(explanation.values,x.loc[idx],show=False,max_display=18)
    plt.title('XGBoost +24 h : contributions prédictives (600 observations test)')
    finish('shap_summary')
    shap.plots.bar(explanation,max_display=18,show=False)
    finish('shap_bar')
    importance=pd.Series(np.abs(explanation.values).mean(axis=0),index=x.columns).sort_values(ascending=False)
    importance.rename('mean_abs_shap').to_csv('resultats/SHAP_importance.csv',index_label='variable')
    examples=[]
    # Cas faible, médian et élevé dans l'échantillon, selon les prédictions.
    preds=models[24].predict(x.loc[idx]);order=np.argsort(preds)
    for name,position in [('faible',order[0]),('typique',order[len(order)//2]),('eleve',order[-1])]:
        shap.plots.waterfall(explanation[int(position)],max_display=14,show=False)
        finish_waterfall('shap_waterfall_'+name)
        e=explanation[int(position)];j=np.argsort(np.abs(e.values))[-5:][::-1]
        examples.append({'cas':name,'station':d.loc[idx[position],'station'],'emise_a':str(d.loc[idx[position],'timestamp']),
            'prediction_non_bornee':float(preds[position]),'base':float(e.base_values),
            'contributions_principales':{x.columns[k]:float(e.values[k]) for k in j}})
    Path('resultats/SHAP_exemples.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf-8')
    np.savez_compressed('outputs/forecasting/shap_24.npz',values=explanation.values,base_values=explanation.base_values,
                        data=explanation.data,feature_names=np.array(x.columns),indices=idx.to_numpy())
    return importance,examples


def prophet_shap_figures():
    """SHAP du modèle retenu : décomposition linéaire exacte du Prophet plat additif.

    Les Fourier sont des variables du modèle transformé; le fond est pris dans
    le fit par station. La reconstruction numérique est obligatoire à chaque station.
    """
    import shap
    from forecasting.features import supervised,partitions
    from forecasting.models import prophet_frame
    b=charger('models/previsionniste.joblib')
    raw=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])
    d,x=supervised(raw,b['stations']);masks=partitions(d)
    report={}
    prophets=charger('models/prophet.joblib')
    for h in [24,48]:
        values,bases,designs,metadata,predictions=[],[],[],[],[]
        for station in b['stations']:
            model=prophets[h][station]
            if model.growth!='flat' or model.seasonality_mode!='additive':
                raise ValueError('La décomposition SHAP exacte exige Prophet plat additif')
            idx=d.loc[masks['test'] & d.station.eq(station)].sample(50,random_state=31).sort_values('timestamp').index
            bg=d.loc[masks['fit'] & d.station.eq(station)].sample(100,random_state=31).sort_values('timestamp').index
            p=prophet_frame(d.loc[idx],x.loc[idx])
            prepared=model.setup_dataframe(p.copy())
            design,*_=model.make_all_seasonality_features(prepared)
            background,*_=model.make_all_seasonality_features(model.setup_dataframe(prophet_frame(d.loc[bg],x.loc[bg])))
            coef=model.params['beta'].mean(axis=0)*model.y_scale
            intercept=float(model.predict_trend(prepared).iloc[0])
            direct=model.predict(p).yhat.to_numpy()
            np.testing.assert_allclose(design.to_numpy()@coef+intercept,direct,atol=1e-6)
            explained=shap.LinearExplainer((coef,intercept),background)(design)
            np.testing.assert_allclose(explained.base_values+explained.values.sum(axis=1),direct,atol=1e-6)
            values.append(explained.values);bases.append(explained.base_values);designs.append(design)
            metadata.append(d.loc[idx,['station','timestamp']]);predictions.append(direct)
        design=pd.concat(designs,ignore_index=True)
        meta=pd.concat(metadata,ignore_index=True);pred=np.concatenate(predictions)
        explanation=shap.Explanation(values=np.concatenate(values),base_values=np.concatenate(bases),
            data=design.to_numpy(),feature_names=list(design))
        shap.summary_plot(explanation.values,design,show=False,max_display=18)
        plt.title(f'Prophet +{h} h : contributions exactes, 600 cas test')
        finish(f'shap_prophet_{h}_summary')
        shap.plots.bar(explanation,max_display=18,show=False)
        finish(f'shap_prophet_{h}_bar')
        importance=pd.Series(np.abs(explanation.values).mean(axis=0),index=design.columns).sort_values(ascending=False)
        importance.rename('mean_abs_shap').to_csv(f'resultats/SHAP_prophet_importance_{h}.csv',index_label='variable')
        examples=[];order=np.argsort(pred)
        for label,pos in [('faible',order[0]),('typique',order[len(order)//2]),('eleve',order[-1])]:
            shap.plots.waterfall(explanation[int(pos)],max_display=14,show=False)
            finish_waterfall(f'shap_prophet_{h}_waterfall_{label}')
            e=explanation[int(pos)];top=np.argsort(np.abs(e.values))[-5:][::-1]
            examples.append({'cas':label,'station':meta.iloc[pos].station,'emise_a':str(meta.iloc[pos].timestamp),
                'prediction_non_bornee':float(pred[pos]),'prediction_operationnelle':float(np.clip(pred[pos],0,1000)),
                'base':float(e.base_values),'contributions_principales':{design.columns[k]:float(e.values[k]) for k in top}})
        report[str(h)]={'modele':'Prophet '+('retenu' if b['selected'][h]=='Prophet' else 'candidat'),'n':len(pred),'background':'100 observations fit par station, graine 31',
            'methode':'SHAP linéaire interventional sur régresseurs standardisés et bases de Fourier; reconstruction vérifiée à 1e-6',
            'limite':'Indépendance des variables du modèle transformé; importance non causale. Les différences entre stations sont dans leurs bases et coefficients.',
            'top_variables':importance.head(10).to_dict(),'exemples':examples}
    Path('resultats/SHAP_prophet_exemples.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def meteo_shap_figures():
    """SHAP (TreeExplainer exact) du modèle XGBoost avec météo prévue, pour chaque horizon."""
    import shap
    from forecasting.features import supervised,partitions,features_meteo
    from forecasting import meteo_prevue
    models=charger('models/xgboost_meteo.joblib')
    b=charger('models/previsionniste.joblib')
    raw=pd.read_csv('data/reference_clean.csv',parse_dates=['timestamp'])
    prev=meteo_prevue.charger()
    d,x=supervised(raw,b['stations']);test=partitions(d)['test']
    report={}
    for h in [24,48]:
        xm=features_meteo(d,x,meteo_prevue.pour_horizon(prev,h))
        mask=test & xm.notna().all(axis=1)
        idx=d.loc[mask].sample(n=600,random_state=31).index
        cols=list(models[h].feature_names_in_)
        explanation=shap.TreeExplainer(models[h])(xm.loc[idx,cols])
        shap.summary_plot(explanation.values,xm.loc[idx,cols],show=False,max_display=18)
        plt.title(f'XGBoost + météo prévue, +{h} h : contributions (600 cas test)')
        finish(f'shap_meteo_{h}_summary')
        shap.plots.bar(explanation,max_display=18,show=False)
        finish(f'shap_meteo_{h}_bar')
        importance=pd.Series(np.abs(explanation.values).mean(axis=0),index=cols).sort_values(ascending=False)
        importance.rename('mean_abs_shap').to_csv(f'resultats/SHAP_meteo_importance_{h}.csv',index_label='variable')
        preds=models[h].predict(xm.loc[idx,cols]);order=np.argsort(preds);examples=[]
        for label,pos in [('faible',order[0]),('typique',order[len(order)//2]),('eleve',order[-1])]:
            shap.plots.waterfall(explanation[int(pos)],max_display=14,show=False)
            finish_waterfall(f'shap_meteo_{h}_waterfall_{label}')
            e=explanation[int(pos)];top=np.argsort(np.abs(e.values))[-5:][::-1]
            examples.append({'cas':label,'station':d.loc[idx[pos],'station'],'emise_a':str(d.loc[idx[pos],'timestamp']),
                'prediction':float(preds[pos]),'base':float(e.base_values),
                'contributions_principales':{cols[k]:float(e.values[k]) for k in top}})
        report[str(h)]={'modele':'XGBoost + météo prévue ('+('retenu' if b['selected'][h]=='XGBoost_meteo' else 'candidat')+')',
            'methode':'TreeExplainer exact, 600 observations test, graine 31',
            'limite':'Contributions du modèle, pas des causes physiques prouvées',
            'top_variables':importance.head(10).to_dict(),'exemples':examples}
    Path('resultats/SHAP_meteo_exemples.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report
