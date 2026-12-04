"""Tests de la version 3 : simulation indépendante, seuils appris, repli de référence,
prévision avec météo prévue, sélection sur 5 saisons, intervalles par niveau,
mesures de détection robustes, pause native LangGraph et carte hors ligne."""
import json
from pathlib import Path

import joblib
from forecasting.stockage import charger
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from agents.calibrateur import AgentCalibrateur, COLONNES, BIAIS_PANNE
from agents.collecteur import AgentCollecteur
from agents.previsionniste import FournisseurMeteo
from agents.recommandeur import AgentRecommandeur
from forecasting import meteo_prevue
from forecasting.features import supervised, latest_complet, features_meteo
from forecasting.protocole import masques_plis, masque_final, intervalles_par_classe, appliquer_intervalles, FIN_ENTRAINEMENT


@pytest.fixture(scope='module')
def ref():
    return pd.read_csv('data/reference_clean.csv', parse_dates=['timestamp'])


def test_simulation_v3_independante_du_calibrateur():
    j = json.loads(Path('data/journal_nettoyage.json').read_text(encoding='utf-8'))
    assert j['bas_cout']['version_simulation'] == 'v3_modele_independant'
    # Le modèle d'erreur simulé démarre au-delà de 35 % d'humidité (exposant 1,3) ;
    # aucune variable du Calibrateur ne reproduit ce terme.
    assert all('kappa' in v for v in j['bas_cout']['parametres'].values())
    toutes = {c for cols in COLONNES.values() for c in cols}
    assert not any('0.35' in c or 'seuil' in c for c in toutes)
    e1 = json.loads(Path('resultats/E1_complet.json').read_text(encoding='utf-8'))
    assert 'transfert_capteur_jamais_vu' in e1
    # Sur un capteur jamais vu, l'erreur est plus forte qu'avec sa propre calibration
    assert e1['transfert_capteur_jamais_vu']['polynomiale_humidite']['moyenne_MAE'] > e1['test_hors_pannes'][e1['selection']]['MAE']


def test_seuils_appris_sur_la_validation():
    for f in ['models/calibrateur.joblib', 'models/calibrateur_complet.joblib']:
        d = charger(f)
        assert 0.1 < d['erreur_max'] < 2
        n, p = d['bandes']['normal'], d['bandes']['panne']
        assert p == BIAIS_PANNE and p[0] < n[0] < 1 < n[1] < p[1]


def test_reference_de_repli_et_peu_de_capteurs():
    c = AgentCollecteur('data')
    a = AgentCalibrateur.charger('models/calibrateur.joblib')
    e = c.run({'heure': pd.Timestamp('2016-04-10 12:00'), 'journal': []})
    e['fenetre_ref'] = e['fenetre_ref'][e['fenetre_ref'].station != 'Wanliu']
    e = a.run(e)
    notes = [j for j in e['journal'] if j['decision'] == 'référence de repli']
    assert notes and notes[0]['capteur'] == 'LC_Wanliu' and 'km' in notes[0]['raison']
    assert e['fiabilite']['LC_Wanliu'] is not None
    a.reinitialiser()
    e2 = c.run({'heure': pd.Timestamp('2016-04-10 12:00'), 'journal': []})
    e2['fenetre_lc'] = e2['fenetre_lc'][e2['fenetre_lc'].sensor_id.isin(['LC_Dongsi', 'LC_Wanliu'])]
    e2 = a.run(e2)
    assert any(j['decision'] == 'comparaison limitée' for j in e2['journal'])


def test_meteo_prevue_erreurs_realistes(ref):
    prev = meteo_prevue.charger()
    m = prev.merge(ref[['timestamp', 'station', 'temperature']].assign(timestamp=lambda d: d.timestamp - pd.Timedelta(hours=24)),
                   on=['timestamp', 'station'])
    err = (m.f24_temperature - m.temperature).dropna()
    assert 1.6 < err.std() < 2.4 and abs(err.mean()) < 0.3
    f = FournisseurMeteo().prevision(pd.Timestamp('2016-04-10 12:00'))
    assert set(f) == {24, 48} and all(len(v) == 12 for v in f.values())


def test_variables_completes_ignorent_le_futur(ref):
    b = charger('models/previsionniste.joblib')
    h = pd.Timestamp('2016-04-10 12:00')
    prev = FournisseurMeteo().prevision(h)
    _, _, a = latest_complet(ref, h, b['stations'], b['features'], prev)
    change = ref.copy()
    change.loc[change.timestamp.gt(h), ['pm25', 'co', 'pressure', 'humidity', 'wind_speed']] = 999
    _, _, c = latest_complet(change, h, b['stations'], b['features'], prev)
    for k in a:
        np.testing.assert_allclose(a[k].to_numpy(), c[k].to_numpy())
    d, x = supervised(ref, b['stations'])
    hors_ligne = features_meteo(d, x, meteo_prevue.pour_horizon(meteo_prevue.charger(), 24)).loc[d.timestamp.eq(h)]
    np.testing.assert_allclose(a[24][hors_ligne.columns].to_numpy(), hors_ligne.to_numpy(), rtol=1e-5)


def test_plis_saisonniers_sans_fuite(ref):
    b = charger('models/previsionniste.joblib')
    d, x = supervised(ref, b['stations'])
    valide = d.complete
    plis = masques_plis(d, valide)
    assert len(plis) == 5
    for nom, fit, ev in plis:
        assert fit.sum() > 0 and ev.sum() > 0 and not (fit & ev).any()
        assert d.loc[fit, 'target_time_48'].max() < d.loc[ev, 'timestamp'].min()
    final = masque_final(d, valide)
    assert d.loc[final, 'target_time_48'].max() < pd.Timestamp(FIN_ENTRAINEMENT)


def test_intervalles_par_classe_couvrent_90():
    rng = np.random.default_rng(0)
    p = rng.uniform(5, 300, 20000)
    y = p + rng.normal(0, 0.2 * p + 5)
    regle = intervalles_par_classe(p[:10000], y[:10000])
    lo, hi = appliquer_intervalles(p[10000:], regle)
    cov = ((y[10000:] >= lo) & (y[10000:] <= hi)).mean()
    assert 0.87 < cov < 0.93 and regle['rayons'][0] < regle['rayons'][-1]


def test_selection_v3_et_resultats():
    e2 = json.loads(Path('resultats/E2_prevision.json').read_text(encoding='utf-8'))
    b = charger('models/previsionniste.joblib')
    assert b['schema_version'] == 2 and set(e2['modeles']) == {'Persistence', 'XGBoost', 'Prophet', 'XGBoost_meteo'}
    for h in ['24', '48']:
        crit = {n: v[h]['selection']['MAE_moyenne_saisons'] for n, v in e2['modeles'].items()}
        assert e2['selection'][h] == min(crit, key=crit.get) == b['selected'][int(h)]
        assert len(e2['modeles']['XGBoost'][h]['plis']) == 5
        assert 0.85 < e2['intervalles'][h]['couverture_test'] < 0.95
    assert e2['modeles']['XGBoost_meteo']['48']['test']['R2'] > 0.4
    assert 'facteur_2.0' in e2['robustesse_meteo']


def test_detection_mesures_robustes():
    e3 = json.loads(Path('resultats/E3_detection_pics.json').read_text(encoding='utf-8'))
    for h, v in e3['horizons'].items():
        assert v['Toujours_depassement']['horaire']['MCC'] == 0
        assert v['Toujours_depassement']['horaire']['exactitude_equilibree'] == 0.5
        assert v['XGBoost_meteo']['horaire']['MCC'] > 0.4
    j = json.loads(Path('resultats/E3_seuil15_journalier.json').read_text(encoding='utf-8'))
    for h, v in j['horizons'].items():
        assert v['Toujours_depassement']['test']['MCC'] == 0
        assert v[j['selection'][h]]['test']['MCC'] > v['Toujours_depassement']['test']['MCC']


def test_pause_native_langgraph_et_reprise(tmp_path):
    from projet31.systeme import SystemeComplet
    path = tmp_path / 'pause.sqlite3'
    s = SystemeComplet(memoire=path, espace='t', recommandeur=AgentRecommandeur(provider='disabled'),
                       demander_validation=lambda c: None)
    e = s.cycle('2017-01-28 02:00')
    assert e['statut'] == 'conseil en attente' and e['conseil_publie'] is None
    assert s.en_pause(e['cycle_id'])
    redemarre = SystemeComplet(memoire=path, espace='t', recommandeur=AgentRecommandeur(provider='disabled'),
                               demander_validation=lambda c: None)
    assert redemarre.en_pause(e['cycle_id'])
    out = redemarre.valider_cycle(e['cycle_id'], False)
    assert out['statut'] == 'conseil refusé' and out['conseil_publie'] is None
    assert not redemarre.en_pause(e['cycle_id'])
    with pytest.raises(ValueError):
        redemarre.valider_cycle(e['cycle_id'], True)


def test_carte_hors_ligne(monkeypatch):
    monkeypatch.setenv('RAHIL_LLM_PROVIDER', 'disabled')
    app = AppTest.from_file(str(Path('app.py').resolve()), default_timeout=120).run()
    app.session_state['mode_carte'] = 'Plan hors ligne'
    app.run()
    assert not app.exception
    app.sidebar.button[0].click().run()
    assert not app.exception


def test_secours_sans_meteo_prevue():
    """Si la prévision météo manque à l'heure du cycle, le Prévisionniste passe au modèle sans météo
    prévue, avec ses propres intervalles, et le note dans le journal."""
    from projet31.systeme import SystemeComplet
    b = charger('models/previsionniste.joblib')
    assert b['secours']['nom'] == 'XGBoost' and set(b['secours']['interval']) == {24, 48}
    e2 = json.loads(Path('resultats/E2_prevision.json').read_text(encoding='utf-8'))
    for h in ['24', '48']:
        assert 0.85 < e2['secours_sans_meteo']['horizons'][h]['couverture_test'] < 0.95
    with pytest.raises(ValueError):
        FournisseurMeteo().prevision('2017-02-27 06:00')
    e = SystemeComplet(recommandeur=AgentRecommandeur(provider='disabled')).cycle('2017-02-27 06:00')
    assert any(j['decision'] == 'modèle de secours' for j in e['journal'])
    assert len(e['previsions']) == 24 and e['previsions'].notna().all().all()
    assert (e['previsions'].pm25_low <= e['previsions'].pm25_pred).all()


def test_modeles_portables_et_integres(tmp_path, monkeypatch):
    """Les modèles XGBoost sont stockés au format JSON officiel (pas en pickle), leurs
    empreintes sont vérifiées, et une version trop ancienne de XGBoost est refusée."""
    import numpy as np
    import xgboost
    from forecasting import stockage
    registre = json.loads(Path('models/EMPREINTES.json').read_text(encoding='utf-8'))
    for nom, attendu in registre.items():
        assert stockage.empreinte(Path('models') / nom) == attendu, nom
    brut = joblib.load('models/xgboost.joblib')
    assert stockage.MARQUEUR in brut[24] and not isinstance(brut[24], xgboost.XGBModel)
    m = stockage.charger('models/xgboost.joblib')[24]
    x = np.random.default_rng(0).normal(size=(50, m.n_features_in_)) * 30
    copie = tmp_path / 'm.joblib'
    stockage.sauver({24: m}, copie)
    np.testing.assert_array_equal(stockage.charger(copie)[24].get_booster().inplace_predict(x),
                                  m.get_booster().inplace_predict(x))
    donnees = bytearray(copie.read_bytes()); donnees[len(donnees) // 2] ^= 1
    copie.write_bytes(bytes(donnees))
    with pytest.raises(stockage.ModeleAltere, match='abîmé'):
        stockage.charger(copie)
    monkeypatch.setattr(xgboost, '__version__', '2.1.4')
    with pytest.raises(stockage.ModeleAltere, match='3.2'):
        stockage.charger('models/xgboost.joblib')


def test_provenance_calibrateur_actuelle():
    from forecasting.stockage import empreinte
    for prov, modele in [('models/calibrateur_provenance.json', 'models/calibrateur.joblib'),
                         ('models/calibrateur_complet_provenance.json', 'models/calibrateur_complet.joblib')]:
        p = json.loads(Path(prov).read_text(encoding='utf-8'))
        assert p['modele_sha256'] == empreinte(modele)
        for f, h in p['donnees_sha256'].items():
            assert empreinte(f) == h, f
        assert p['methode_choisie'] == 'polynomiale_humidite'
