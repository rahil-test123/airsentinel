import copy
import json
import pandas as pd
import pytest
from projet31.memoire import Memoire
from projet31.fusion import fusionner
from projet31.contrats import forecast_fiche
from projet31.collecte import normaliser_openaq,OpenAQ,ErreurCollecte,etat_couverture,obtenir
from projet31.systeme import SystemeComplet
from projet31.critique import CritiqueLocal
from agents.recommandeur import AgentRecommandeur


def test_sqlite_roundtrip_and_namespace(tmp_path):
    db=tmp_path/'memory.sqlite3'
    m=Memoire(db,'a')
    state={'heure':pd.Timestamp('2016-04-10 12:00'),'statut':'conseil en attente',
        'previsions':pd.DataFrame({'timestamp':[pd.Timestamp('2016-04-11')],'pm25':[10.5]}),
        'journal':[{'agent':'Critique','decision':'rejet','raison':'nombre inventé'}]}
    ident=m.sauver(state,{'exclus':{'LC_X':'panne'}})
    restored=Memoire(db,'a')
    pd.testing.assert_frame_equal(restored.charger_cycle(ident)['previsions'],state['previsions'])
    assert restored.restaurer_agents()['exclus']=={'LC_X':'panne'}
    assert Memoire(db,'b').dernier_cycle() is None
    with pytest.raises(KeyError):Memoire(db,'b').charger_cycle(ident)


def test_fusion_exclusion_future_and_fallback():
    ref=pd.DataFrame({'station':['a']*3,'timestamp':pd.date_range('2016-01-01',periods=3,freq='h'),'pm25':[1.,2.,3.]})
    lc=pd.DataFrame({'station_ref':['a']*4,'timestamp':pd.date_range('2016-01-01',periods=4,freq='h'),
        'sensor_id':['x']*4,'pm25_cal':[10.,float('nan'),30.,999.],'pm25_raw':[15.,25.,35.,999.]})
    out,proof=fusionner(ref,lc)
    assert out.pm25.tolist()==[10.,2.,30.]
    assert proof['replis_reference']==1
    out,_=fusionner(ref,lc,exclus=['x'])
    pd.testing.assert_frame_equal(out,ref)


def test_openaq_unit_time_and_invalid_measurements():
    start=pd.Timestamp('2026-12-01T00:00Z');end=start+pd.Timedelta(hours=2)
    rows=[{'parameter':{'name':'pm25','units':'µg/m³'},'value':v,
           'period':{'datetimeTo':{'utc':str(start+pd.Timedelta(hours=h))}}} for h,v in [(1,12),(1,13),(2,-1),(3,99)]]
    d=normaliser_openaq(rows,42,start,end)
    assert len(d)==1 and d.pm25.iloc[0]==13 and d.timestamp.iloc[0]==start+pd.Timedelta(hours=1)
    rows[0]['parameter']['units']='AQI'
    with pytest.raises(ErreurCollecte,match='AQI'):normaliser_openaq(rows,42,start,end)


def test_openaq_missing_key_and_staleness(monkeypatch):
    monkeypatch.delenv('OPENAQ_API_KEY',raising=False)
    monkeypatch.setattr('projet31.collecte.load_dotenv',lambda:None)
    with pytest.raises(ErreurCollecte,match='manquante'):OpenAQ()
    d=pd.DataFrame({'timestamp':[pd.Timestamp('2026-12-01T01:00Z')],'sensor_id':['1']})
    assert etat_couverture(d,pd.Timestamp('2026-12-01T06:00Z'))['statut']!='récent'
    assert not etat_couverture(d,pd.Timestamp('2026-12-01T02:00Z'))['prevision_autorisee']


def test_quota_retry_and_header_not_in_url(monkeypatch):
    calls=[]
    class Response:
        headers={'Retry-After':'1'}
        def __init__(self,status):self.status_code=status
        def json(self):return {'results':[]}
        def raise_for_status(self):pass
    class Client:
        def get(self,url,**kwargs):
            calls.append((url,kwargs));return Response(429 if len(calls)==1 else 200)
    monkeypatch.setattr('projet31.collecte.time.sleep',lambda s:None)
    c=OpenAQ(cle='test-secret',session=Client());c.stations()
    assert len(calls)==2 and 'test-secret' not in calls[0][0]
    assert calls[0][1]['headers']['X-API-Key']=='test-secret'


def test_forecast_utc_keeps_instant():
    p=pd.DataFrame({'emise_a':[pd.Timestamp('2016-04-10 12:00')],'station':['Dongsi'],'horizon_h':[24],
        'cible':[pd.Timestamp('2016-04-11 12:00')],'pm25_pred':[50.],'pm25_low':[0.],'pm25_high':[100.],'peak':[0]})
    out=forecast_fiche(p)
    assert str(out.timestamp.iloc[0])=='2016-04-10 04:00:00+00:00'
    assert out.cible_utc.iloc[0]-out.timestamp.iloc[0]==pd.Timedelta(hours=24)


def test_reprise_validation_and_agent_memory(tmp_path):
    path=tmp_path/'restart.sqlite3'
    s=SystemeComplet(memoire=path,espace='test',recommandeur=AgentRecommandeur(provider='disabled'),demander_validation=lambda c:None)
    e=s.cycle('2016-04-10 12:00')
    assert len(e['capteurs'])==5
    # Porte humaine testée avec le même état réel, niveau du brouillon explicitement forcé.
    pending=copy.deepcopy(e)
    pending.pop('cycle_id',None)
    pending['statut']='conseil en attente';pending['conseil_publie']=None
    pending['validation']={'requise':True,'statut':'en attente'}
    s.calibrateur.exclus['LC_Tiantan']='panne'
    ident=s.memoire.sauver(pending,s._memoire_agents())
    restarted=SystemeComplet(memoire=path,espace='test',recommandeur=AgentRecommandeur(provider='disabled'))
    assert restarted.calibrateur.exclus['LC_Tiantan']=='panne'
    assert restarted.memoire.charger_cycle(ident)['conseil_publie'] is None
    out=restarted.valider_cycle(ident,True)
    assert out['statut']=='publié' and out['conseil_publie']==out['conseil']
    with pytest.raises(ValueError):restarted.valider_cycle(ident,True)


def test_llm_relecture_rejects_invalid_boolean(monkeypatch):
    class Response:
        def raise_for_status(self):pass
        def json(self):return {'response':json.dumps({'valide':'false','raison':'non'})}
    monkeypatch.setattr('projet31.critique.requests.post',lambda *a,**k:Response())
    verdict,reason=CritiqueLocal.relecture_llm({}, {})
    assert verdict is None and 'indisponible' in reason


def test_five_sensors_preserve_original_streams():
    from pathlib import Path
    import hashlib
    proof=json.loads(Path('resultats/E1_complet.json').read_text(encoding='utf-8'))
    assert len(proof['capteurs'])==5 and proof['simulation']
    assert hashlib.sha256(Path('data/low_cost_raw.csv').read_bytes()).hexdigest()==proof['source_initiale_sha256']
    sample=pd.read_csv('data/sample.csv')
    assert sample.sensor_type.eq('reference').any() and sample.sensor_type.eq('low_cost').any()
    assert pd.to_datetime(sample.timestamp,utc=True).notna().all()


def test_concurrent_decisions_publish_once(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    path=tmp_path/'concurrence.sqlite3'
    m=Memoire(path,'operateurs')
    ident=m.sauver({'heure':pd.Timestamp('2017-01-28 02:00'),'statut':'conseil en attente',
        'critique':{'valide':True},'conseil':{'texte_public':'Limitez les efforts.'},'conseil_publie':None,'journal':[]},{})
    def approve(_):
        try:return Memoire(path,'operateurs').decider(ident,True)['statut']
        except ValueError:return 'déjà traité'
    with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(approve,range(4)))
    assert results.count('publié')==1 and results.count('déjà traité')==3
    assert len(m.charger_cycle(ident)['journal'])==1
