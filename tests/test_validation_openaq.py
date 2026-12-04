"""Une connexion ne doit jamais devenir une fausse preuve de réseau réel."""
import json
import pandas as pd
from scripts.valider_openaq import inventaire_pm25, valider
from projet31.collecte import ErreurCollecte, OpenAQ


def test_non_reference_ne_prouve_pas_un_capteur_bas_cout():
    lieux = [{'id': 1, 'isMonitor': False, 'sensors': [
        {'id': 10, 'parameter': {'name': 'pm25', 'units': 'µg/m³'}},
        {'id': 11, 'parameter': {'name': 'pm25', 'units': 'AQI'}}]}]
    inventaire = inventaire_pm25(lieux)
    assert len(inventaire) == 1
    assert inventaire[0]['classe'] == 'instrument_a_qualifier'


def test_cle_absente_ne_produit_pas_de_succes(tmp_path, monkeypatch):
    monkeypatch.delenv('OPENAQ_API_KEY', raising=False)
    def sans_cle():
        raise ErreurCollecte('OPENAQ_API_KEY manquante')
    preuve, rapport = valider('casablanca', tmp_path, client_factory=sans_cle)
    assert preuve['statut'] == 'cle_absente'
    assert not preuve['acces_authentifie'] and preuve['mesures_telechargees'] == 0
    assert json.loads(rapport.read_text(encoding='utf-8')) == preuve


def test_authentification_sans_mesures_ne_valide_pas_la_collecte(tmp_path):
    class Vide:
        def lire(self, route, **params):
            return {'results': []}
    preuve, _ = valider('pekin', tmp_path, client_factory=Vide)
    assert preuve['acces_authentifie']
    assert preuve['statut'] == 'acces_confirme_sans_mesures'
    assert preuve['couverture_six_mois_communs'] == 'non_verifiee'
    assert not preuve['prevision_actuelle_autorisee']


def test_requete_horaire_utilise_les_bornes_api_v3_et_filtre_la_reponse():
    debut = pd.Timestamp('2026-12-01T00:00Z')
    fin = debut + pd.Timedelta(hours=2)
    class Reponse:
        status_code = 200
        def raise_for_status(self):
            pass
        def json(self):
            return {'results': [
                {'parameter': {'name': 'pm25', 'units': 'µg/m³'}, 'value': 12,
                 'period': {'datetimeTo': {'utc': str(debut + pd.Timedelta(hours=h))}}}
                for h in [1, 3]]}
    class ClientStrict:
        def get(self, url, **kw):
            # Une API stricte ignore/refuse date_from et date_to ; les bornes v3 sont datetime_*.
            assert kw['params'] == {'datetime_from': debut.isoformat(), 'datetime_to': fin.isoformat(),
                                    'limit': 1000, 'page': 1}
            assert kw['headers']['X-API-Key'] == 'test-secret'
            assert 'test-secret' not in url
            return Reponse()
    mesures = OpenAQ(cle='test-secret', session=ClientStrict()).heures(10, debut, fin)
    assert len(mesures) == 1 and mesures.timestamp.iloc[0] == debut + pd.Timedelta(hours=1)
