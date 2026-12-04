import hashlib
import json
from pathlib import Path
import joblib
from forecasting.stockage import charger
import numpy as np
import pandas as pd
import pytest

from agents.previsionniste import AgentPrevisionniste
from agents.recommandeur import AgentRecommandeur
from agents.critique import AgentCritique
from agents.regles import resume_previsions
from forecasting.features import latest,supervised,partitions,FORBIDDEN
from superviseur import Superviseur


@pytest.fixture(scope='module')
def sup():
    return Superviseur(recommandeur=AgentRecommandeur(provider='disabled'),demander_validation=lambda c:None)


@pytest.fixture(scope='module')
def state(sup):
    return sup.cycle('2016-04-10 12:00')


def test_preservation():
    hashes=json.loads(Path('.audit/protected_hashes.json').read_text(encoding='utf-8'))
    for file,expected in hashes.items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==expected,file


def test_forecast_contract(state):
    p=state['previsions']
    assert list(p)==['emise_a','station','lat','lon','horizon_h','cible','pm25_pred','pm25_low','pm25_high','peak']
    assert len(p)==24 and p.station.nunique()==12
    assert not p.isna().any().any()
    assert not p.duplicated(['station','horizon_h']).any()
    assert set(p.horizon_h)=={24,48}
    assert (p.cible-p.emise_a).eq(pd.to_timedelta(p.horizon_h,unit='h')).all()
    assert p.pm25_pred.between(0,1000).all()
    assert (p.pm25_low<=p.pm25_pred).all() and (p.pm25_pred<=p.pm25_high).all()
    assert p.peak.eq(p.pm25_pred.gt(75).astype(int)).all()
    assert not AgentCritique.verifier_prevision(p)
    assert any(j['agent']=='Prévisionniste' for j in state['journal'])


def test_online_offline_and_forbidden(sup):
    agent=sup.previsionniste;b=agent.modele
    raw=sup.collecteur.ref
    d,x=supervised(raw,b['stations'])
    h=pd.Timestamp('2016-04-10 12:00')
    meta,online=latest(raw,h,b['stations'],b['features'])
    np.testing.assert_allclose(online,x.loc[d.timestamp.eq(h)],rtol=1e-6)
    assert not FORBIDDEN.intersection(online.columns)
    changed=raw.copy()
    changed.loc[changed.timestamp.gt(h),'pm25']=999
    for col in ['pm25_raw','pm25_flag','pm25_24h_mean','peak']:
        changed[col]=123
    _,other=latest(changed,h,b['stations'],b['features'])
    pd.testing.assert_frame_equal(online,other)


def test_partitions_purged(sup):
    b=sup.previsionniste.modele
    d,_=supervised(sup.collecteur.ref,b['stations'])
    m=partitions(d)
    assert d.loc[m['fit'],'target_time_48'].max()<d.loc[m['selection'],'timestamp'].min()
    assert d.loc[m['selection'],'target_time_48'].max()<d.loc[m['calibration'],'timestamp'].min()
    assert d.loc[m['calibration'],'target_time_48'].max()<d.loc[m['test'],'timestamp'].min()
    assert d.loc[m['test'],'target_split_48'].eq('test').all()
    assert not any((m[a]&m[b]).any() for a,b in [('fit','test'),('selection','calibration')])


def test_short_and_missing_history(sup):
    b=sup.previsionniste.modele;h=pd.Timestamp('2016-04-10 12:00')
    raw=sup.collecteur.ref
    with pytest.raises(ValueError):
        latest(raw.loc[raw.timestamp.between(h-pd.Timedelta(hours=23),h)],h,b['stations'],b['features'])
    with pytest.raises(ValueError):
        latest(raw.loc[raw.station.ne(b['stations'][0])],h,b['stations'],b['features'])


def test_advice_fallback_contract(state):
    c=state['conseil']
    assert set(c)=={'niveau','horizon_h','texte_public','texte_sensibles','version','auteur'}
    assert c['niveau']==resume_previsions(state['previsions'])['niveau']
    assert 'déterministe' in c['auteur']
    assert not AgentCritique.verifier_conseil(c,state['previsions'])
    assert state['critique']['valide'] and state['statut']=='publié'


def test_llm_structured_call_and_rejection_feedback(state,monkeypatch):
    from agents import recommandeur as module
    seen=[]
    class Response:
        def raise_for_status(self):
            pass
        def json(self):
            return {'response':json.dumps({'texte_public':'Limitez les efforts intenses dehors.',
                'texte_sensibles':'Personnes sensibles : évitez les activités intenses dehors.'})}
    def post(url,**kwargs):
        seen.append(kwargs['json']);return Response()
    monkeypatch.setattr(module.requests,'post',post)
    a=AgentRecommandeur(provider='ollama')
    e={'heure':state['heure'],'previsions':state['previsions'],'journal':[],'essais_conseil':1,
       'critique':{'raisons':['chiffre inventé à corriger']}}
    out=a.run(e)
    assert out is e and out['essais_conseil']==2
    assert 'LLM Ollama' in out['conseil']['auteur']
    assert 'chiffre inventé à corriger' in seen[0]['prompt']
    assert isinstance(seen[0]['format'],dict)
    assert not AgentCritique.verifier_conseil(out['conseil'],out['previsions'])


def test_llm_unavailable_is_honest(state,monkeypatch):
    from agents import recommandeur as module
    def fail(*args,**kwargs):
        raise module.requests.ConnectionError('indisponible')
    monkeypatch.setattr(module.requests,'post',fail)
    e={'heure':state['heure'],'previsions':state['previsions'],'journal':[]}
    AgentRecommandeur(provider='ollama').run(e)
    assert 'déterministe' in e['conseil']['auteur']
    assert 'indisponible' in e['journal'][-1]['raison']


def test_rejection_loop(sup):
    e=sup.cycle('2016-04-10 12:00',injecter_erreur_conseil=True)
    assert e['essais_conseil']==2 and e['critique']['valide']
    assert any(j['decision']=='rejet (conseil)' for j in e['journal'])
    assert e['conseil_publie']==e['conseil']


@pytest.mark.parametrize('decision,expected',[(None,'conseil en attente'),(False,'conseil refusé'),(True,'publié')])
def test_human_gate(sup,decision,expected):
    # Tester la porte réelle avec un état forcé au niveau très élevé, indépendamment du modèle.
    e={'heure':pd.Timestamp('2016-12-20 12:00'),'journal':[],
       'conseil':{'niveau':'très élevé'},'lc_calibre':pd.DataFrame(columns=['timestamp','sensor_id','station_ref','lat','lon','pm25_raw','pm25_cal'])}
    sup.demander_validation=lambda c:decision
    sup._validation_humaine(e)
    sup._publier(e)
    assert e['statut']==expected
    assert (e['conseil_publie'] is not None)==(decision is True)
    sup.demander_validation=lambda c:None


@pytest.mark.parametrize('hour',[ '2016-06-02 12:00','2015-11-10 18:00','2016-09-06 12:00','2016-12-20 12:00'])
def test_full_graph_scenarios(sup,hour):
    e=sup.cycle(hour)
    assert e['critique']['valide'] and len(e['previsions'])==24
    if e['statut']=='publié':
        assert e['conseil_publie'] is not None


def test_model_provenance():
    b=charger('models/previsionniste.joblib')
    assert b['provenance']['reference_sha256']==hashlib.sha256(Path('data/reference_clean.csv').read_bytes()).hexdigest()
    e2=json.loads(Path('resultats/E2_prevision.json').read_text(encoding='utf-8'))
    for h in [24,48]:
        crit=lambda n:e2['modeles'][n][str(h)]['selection'].get('MAE_moyenne_saisons',e2['modeles'][n][str(h)]['selection']['MAE'])
        winner=min(e2['modeles'],key=crit)
        assert b['selected'][h]==winner
        assert b['interval_radius'][h]>0


def test_no_paid_api_without_explicit_optin(state,monkeypatch):
    from agents import recommandeur as module
    monkeypatch.setenv('RAHIL_ALLOW_PAID_API','false')
    monkeypatch.setattr(module.requests,'post',lambda *a,**k:pytest.fail('Appel payant inattendu'))
    e={'heure':state['heure'],'previsions':state['previsions'],'journal':[]}
    AgentRecommandeur(provider='groq').run(e)
    assert 'déterministe' in e['conseil']['auteur']


@pytest.mark.parametrize('texts',[
    ('Restez dehors 30 minutes.','Personnes sensibles : évitez les efforts.'),
    ('Limitez les efforts.','Limitez les efforts.'),
    ('Restez une heure dehors.','Personnes sensibles : évitez les efforts.'),
])
def test_malformed_semantic_llm_output_falls_back(state,monkeypatch,texts):
    from agents import recommandeur as module
    class Response:
        def raise_for_status(self):
            pass
        def json(self):
            return {'response':json.dumps(dict(zip(['texte_public','texte_sensibles'],texts)))}
    monkeypatch.setattr(module.requests,'post',lambda *a,**k:Response())
    e={'heure':state['heure'],'previsions':state['previsions'],'journal':[]}
    AgentRecommandeur(provider='ollama').run(e)
    assert 'déterministe' in e['conseil']['auteur']


def test_json_array_is_not_a_structured_advice(state,monkeypatch):
    from agents import recommandeur as module
    class Response:
        def raise_for_status(self):
            pass
        def json(self):
            return {'response':'["texte_public", "texte_sensibles"]'}
    monkeypatch.setattr(module.requests,'post',lambda *a,**k:Response())
    e={'heure':state['heure'],'previsions':state['previsions'],'journal':[]}
    AgentRecommandeur(provider='ollama').run(e)
    assert 'déterministe' in e['conseil']['auteur']
