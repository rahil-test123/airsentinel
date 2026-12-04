"""Validation réelle OpenAQ : accès, inventaire PM2.5 et échantillon horaire UTC.

Un inventaire de stations ne prouve ni six mois communs ni cinq capteurs bas coût.
La clé reste dans l'environnement ou .env, jamais dans les preuves enregistrées.
"""
import argparse
import getpass
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from dotenv import load_dotenv, set_key
from projet31.collecte import OpenAQ, ErreurCollecte, etat_couverture

VILLES = {'casablanca': (33.5731, -7.5898), 'pekin': (39.98, 116.40)}
UNITES = {'µg/m³', 'µg/m3', 'ug/m3'}


def inventaire_pm25(locations):
    lignes = []
    for lieu in locations:
        for capteur in lieu.get('sensors', []):
            param = capteur.get('parameter') or {}
            if param.get('name') != 'pm25':
                continue
            unite = str(param.get('units', '')).replace('μ', 'µ')
            if unite not in UNITES:
                continue
            monitor = lieu.get('isMonitor')
            # « non référence » n'implique pas « capteur bas coût ».
            classe = 'reference_declaree' if monitor is True else 'instrument_a_qualifier'
            lignes.append({'location_id': lieu['id'], 'station': lieu.get('name'),
                           'sensor_id': capteur['id'], 'unite': unite, 'classe': classe,
                           'instruments': lieu.get('instruments', []),
                           'licences': lieu.get('licenses', []),
                           'source': f"https://api.openaq.org/v3/locations/{lieu['id']}"})
    return lignes


def valider(ville, sortie, echantillons=3, client_factory=None):
    """Écrit aussi une preuve explicite lorsqu'une clé ou des mesures manquent."""
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    maintenant = pd.Timestamp.now(tz='UTC')
    dossier = sortie / 'details' / (ville + '_' + maintenant.strftime('%Y%m%dT%H%M%S%fZ'))
    dossier.mkdir(parents=True)
    latitude, longitude = VILLES[ville]
    preuve = {'ville': ville, 'verifie_le_utc': maintenant.isoformat(),
              'source': OpenAQ.URL, 'coordonnees': [latitude, longitude], 'rayon_m': 25000,
              'statut': 'en_attente', 'acces_authentifie': False,
              'mesures_telechargees': 0, 'echantillons': [], 'dossier_details': str(dossier),
              'couverture_six_mois_communs': 'non_verifiee',
              'capteurs_bas_cout_physiques': 'non_qualifies',
              'prevision_actuelle_autorisee': False,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        client = (client_factory or OpenAQ)()
        lieux = []
        for page in range(1, 21):
            body = client.lire('/locations', coordinates=f'{latitude},{longitude}',
                               radius=25000, limit=100, page=page)
            part = body.get('results')
            if not isinstance(part, list):
                raise ErreurCollecte('Format de liste de stations inattendu')
            preuve['acces_authentifie'] = True
            lieux.extend(part)
            if len(part) < 100:
                preuve['inventaire_complet'] = True
                break
            time.sleep(1.05)
        else:
            preuve['inventaire_complet'] = False
        (dossier / 'stations.json').write_text(json.dumps(lieux, ensure_ascii=False, indent=2), encoding='utf-8')
        capteurs = inventaire_pm25(lieux)
        preuve['inventaire_pm25'] = capteurs
        preuve['stations_pm25'] = len({c['location_id'] for c in capteurs})
        preuve['stations_reference_declaree'] = len({c['location_id'] for c in capteurs if c['classe'] == 'reference_declaree'})
        preuve['instruments_a_qualifier'] = sum(c['classe'] == 'instrument_a_qualifier' for c in capteurs)
        # Échantillon de mesures récentes ; si nécessaire, dernier historique disponible,
        # identifié comme tel dans la preuve, sans le présenter comme temps réel.
        for capteur in capteurs:
            if sum(e.get('lignes', 0) > 0 for e in preuve['echantillons']) >= echantillons:
                break
            ident = int(capteur['sensor_id'])
            essai = {'sensor_id': ident, 'location_id': capteur['location_id']}
            try:
                time.sleep(1.05)
                details = client.lire(f'/sensors/{ident}').get('results', [])
                if not details:
                    raise ErreurCollecte('Métadonnées du capteur absentes')
                metadata = details[0]
                essai['premiere_mesure'] = metadata.get('datetimeFirst')
                essai['derniere_mesure'] = metadata.get('datetimeLast')
                fin = maintenant.floor('h')
                debut = fin - pd.Timedelta(hours=72)
                time.sleep(1.05)
                mesures = client.heures(ident, debut, fin)
                essai['periode'] = '72_dernieres_heures'
                derniere = (metadata.get('datetimeLast') or {}).get('utc')
                if mesures.empty and derniere:
                    fin = min(pd.Timestamp(derniere).tz_convert('UTC').ceil('h'), maintenant)
                    debut = fin - pd.Timedelta(hours=72)
                    time.sleep(1.05)
                    mesures = client.heures(ident, debut, fin)
                    essai['periode'] = 'dernier_historique_disponible'
                essai.update(debut_utc=debut.isoformat(), fin_utc=fin.isoformat(), lignes=len(mesures))
                essai['etat_couverture'] = etat_couverture(mesures, maintenant)
                if len(mesures):
                    fichier = dossier / f'mesures_{ident}.csv'
                    mesures.to_csv(fichier, index=False)
                    essai['fichier'] = str(fichier)
                    essai['sha256'] = hashlib.sha256(fichier.read_bytes()).hexdigest()
                    preuve['mesures_telechargees'] += len(mesures)
            except (ErreurCollecte, ValueError, KeyError):
                essai['statut'] = 'echantillon_indisponible'
            preuve['echantillons'].append(essai)
            if len(preuve['echantillons']) >= max(10, echantillons):
                break
        preuve['statut'] = 'collecte_authentifiee_confirmee' if preuve['mesures_telechargees'] else 'acces_confirme_sans_mesures'
    except ErreurCollecte as err:
        # Le client ne contient jamais la clé dans les messages d'erreur.
        preuve['statut'] = 'cle_absente' if not os.getenv('OPENAQ_API_KEY') else 'collecte_non_validee'
        preuve['raison'] = str(err)
    rapport = sortie / f'validation_openaq_{ville}.json'
    contenu = json.dumps(preuve, ensure_ascii=False, indent=2)
    (dossier / 'validation.json').write_text(contenu, encoding='utf-8')
    rapport.write_text(contenu, encoding='utf-8')
    return preuve, rapport


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ville', choices=VILLES, default='casablanca')
    p.add_argument('--env', type=Path, default=ROOT / '.env')
    p.add_argument('--sortie', type=Path, default=ROOT / 'data/actuelles/validation')
    p.add_argument('--configurer', action='store_true', help='Saisir la clé localement, sans affichage')
    args = p.parse_args(argv)
    if args.configurer:
        cle = getpass.getpass('Clé API OpenAQ (saisie masquée, jamais envoyée dans le chat) : ').strip()
        if not cle or '\n' in cle or '\r' in cle:
            p.error('Clé vide ou contenant un saut de ligne')
        args.env.parent.mkdir(parents=True, exist_ok=True)
        set_key(str(args.env), 'OPENAQ_API_KEY', cle, quote_mode='always')
        os.environ['OPENAQ_API_KEY'] = cle
    load_dotenv(args.env, override=False)
    preuve, rapport = valider(args.ville, args.sortie)
    print(f"Statut : {preuve['statut']} ; mesures téléchargées : {preuve['mesures_telechargees']}")
    print(f'Preuve : {rapport}')
    print('Le réseau de 3 stations / 5 capteurs sur 6 mois reste à qualifier séparément.')
    return 0 if preuve['statut'] == 'collecte_authentifiee_confirmee' else 2


if __name__ == '__main__':
    raise SystemExit(main())
