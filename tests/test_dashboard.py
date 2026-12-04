from pathlib import Path
import copy
import pandas as pd
from streamlit.testing.v1 import AppTest
from agents.recommandeur import AgentRecommandeur
from superviseur import Superviseur


def test_dashboard_cycle_horizons_and_station_filter(monkeypatch):
    monkeypatch.setenv('RAHIL_LLM_PROVIDER','disabled')
    app=AppTest.from_file(str(Path('app.py').resolve()),default_timeout=120).run()
    assert not app.exception
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert len(app.tabs)==7
    assert app.session_state['etat']['critique']['valide']
    app.sidebar.radio[0].set_value(48).run()
    assert not app.exception
    app.sidebar.multiselect[0].set_value([]).run()
    assert not app.exception


def test_dashboard_requires_manual_approval(monkeypatch):
    monkeypatch.setenv('RAHIL_LLM_PROVIDER','disabled')
    pred=pd.read_csv('outputs/forecasting/predictions_test.csv')
    med=pred[pred.horizon_h.eq(24)].groupby('emise_a').pm25_pred.median()
    hour=med[med>=150].index[0]
    s=Superviseur(recommandeur=AgentRecommandeur(provider='disabled'),demander_validation=lambda c:None)
    e=s.cycle(hour)
    assert e['statut']=='conseil en attente'
    app=AppTest.from_file(str(Path('app.py').resolve()),default_timeout=120)
    app.session_state['etat']=copy.deepcopy(e)
    app.session_state['journal']=copy.deepcopy(e['journal'])
    app.session_state['decision_humaine']=None
    app.run()
    assert not app.exception
    assert not any('Conseil publié' in m.value for m in app.markdown)
    approve=next(b for b in app.button if b.label=='Valider et publier')
    approve.click().run()
    assert not app.exception
    assert app.session_state['etat']['statut']=='publié'
    assert any('Conseil publié' in m.value for m in app.markdown)


def test_home_starts_simulation_and_returns_without_publishing_a_preview(monkeypatch):
    monkeypatch.setenv('RAHIL_LLM_PROVIDER','disabled')
    app=AppTest.from_file(str(Path('app.py').resolve()),default_timeout=120).run()
    assert not app.exception
    assert 'etat' not in app.session_state
    assert not any('Conseil publié' in m.value for m in app.markdown)
    home_launch=next(b for b in app.button if b.label=='Lancer l’analyse')
    home_launch.click().run()
    assert not app.exception
    assert app.session_state['etat']['critique']['valide']
    assert len(app.tabs)==7
    back=next(b for b in app.sidebar.button if b.label=='Retour à l’accueil')
    back.click().run()
    assert not app.exception
    assert 'etat' not in app.session_state
    assert any(b.label=='Lancer l’analyse' for b in app.button)


def test_scenario_reaches_real_human_gate(monkeypatch):
    monkeypatch.setenv('RAHIL_LLM_PROVIDER','disabled')
    app=AppTest.from_file(str(Path('app.py').resolve()),default_timeout=120).run()
    next(w for w in app.sidebar.selectbox if w.label=='Scénario').set_value('Risque très élevé (28/01/2017)').run()
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert app.session_state['etat']['statut']=='conseil en attente'
    assert app.session_state['etat']['conseil_publie'] is None
    next(b for b in app.button if b.label=='Valider et publier').click().run()
    assert not app.exception and app.session_state['etat']['statut']=='publié'
