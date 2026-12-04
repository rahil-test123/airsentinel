"""Enregistrement et chargement portables des modèles.

Pourquoi : un modèle XGBoost enregistré par pickle n'est pas garanti lisible avec une autre
version de XGBoost ou sur une autre machine (documentation XGBoost, « saving model »).
Ici, chaque modèle XGBoost est converti dans le format officiel portable de XGBoost (JSON)
avant l'écriture, puis reconstruit au chargement. Les autres objets (régressions,
Prophet, tableaux) sont enregistrés normalement.

Chaque écriture met aussi à jour models/EMPREINTES.json (SHA-256 par fichier). Au
chargement, un fichier dont l'empreinte ne correspond pas est signalé clairement au lieu
de provoquer une erreur obscure (fichier tronqué, modifié pendant un transfert, etc.).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib

MARQUEUR = '__modele_xgboost_json__'
EMPREINTES = 'EMPREINTES.json'
# Depuis XGBoost 3.1, la valeur de départ des modèles est stockée sous forme de vecteur
# ("[8.05E1]"). Les versions antérieures la lisent mal : le modèle se charge mais ses
# prévisions sont décalées (jusqu'à 80 µg/m³ constaté). 3.2 est la plus ancienne version
# vérifiée sur nos modèles (prévisions identiques à 3.4.1).
XGBOOST_MINIMUM = (3, 2)


def _version(texte):
    return tuple(int(''.join(c for c in x if c.isdigit()) or 0) for x in texte.split('.')[:2])


def verifier_xgboost():
    xgb = _xgb()
    if xgb is not None and _version(xgb.__version__) < XGBOOST_MINIMUM:
        raise ModeleAltere(
            f'XGBoost {xgb.__version__} est installé ; les modèles demandent XGBoost '
            f'{XGBOOST_MINIMUM[0]}.{XGBOOST_MINIMUM[1]} ou plus récent (sinon les prévisions seraient fausses). '
            'Mettre à jour : python -m pip install -r requirements.txt')


class ModeleAltere(RuntimeError):
    """Fichier de modèle absent ou différent de celui qui a été enregistré."""


def _xgb():
    try:
        import xgboost
        return xgboost
    except ImportError:  # pragma: no cover
        return None


def vers_portable(objet):
    """Remplace récursivement les modèles XGBoost par leur forme JSON officielle."""
    xgb = _xgb()
    if xgb is not None and isinstance(objet, xgb.XGBModel):
        return {MARQUEUR: type(objet).__name__, 'version_xgboost': xgb.__version__, 'parametres': objet.get_params(),
                'modele_json': bytes(objet.get_booster().save_raw('json')).decode('utf-8')}
    if isinstance(objet, dict):
        return type(objet)((k, vers_portable(v)) for k, v in objet.items())
    if isinstance(objet, list):
        return [vers_portable(v) for v in objet]
    if isinstance(objet, tuple):
        return tuple(vers_portable(v) for v in objet)
    return objet


def depuis_portable(objet):
    """Reconstruit les modèles XGBoost (accepte aussi les anciens fichiers pickle)."""
    if isinstance(objet, dict) and MARQUEUR in objet:
        verifier_xgboost()
        xgb = _xgb()
        modele = getattr(xgb, objet[MARQUEUR])(**objet['parametres'])
        modele.load_model(bytearray(objet['modele_json'].encode('utf-8')))
        return modele
    if isinstance(objet, dict):
        return type(objet)((k, depuis_portable(v)) for k, v in objet.items())
    if isinstance(objet, list):
        return [depuis_portable(v) for v in objet]
    if isinstance(objet, tuple):
        return tuple(depuis_portable(v) for v in objet)
    return objet


def empreinte(chemin) -> str:
    h = hashlib.sha256()
    with open(chemin, 'rb') as f:
        for bloc in iter(lambda: f.read(1 << 20), b''):
            h.update(bloc)
    return h.hexdigest()


def _registre(chemin: Path) -> Path:
    return chemin.parent / EMPREINTES


def _lire_registre(chemin: Path) -> dict:
    r = _registre(chemin)
    return json.loads(r.read_text(encoding='utf-8')) if r.exists() else {}


def sauver(objet, chemin, compress=3):
    """Écrit le modèle sous forme portable et enregistre son empreinte."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vers_portable(objet), chemin, compress=compress)
    registre = _lire_registre(chemin)
    registre[chemin.name] = empreinte(chemin)
    _registre(chemin).write_text(json.dumps(dict(sorted(registre.items())), indent=2) + '\n', encoding='utf-8')
    return chemin


def verifier(chemin) -> None:
    """Lève ModeleAltere si le fichier manque ou ne correspond pas à son empreinte enregistrée."""
    chemin = Path(chemin)
    if not chemin.exists():
        raise ModeleAltere(f'Modèle introuvable : {chemin}. Relancer les scripts d’entraînement (voir README).')
    attendu = _lire_registre(chemin).get(chemin.name)
    if attendu and empreinte(chemin) != attendu:
        raise ModeleAltere(
            f'Le fichier {chemin} est différent de celui qui a été enregistré (empreinte SHA-256). '
            'Il a probablement été abîmé pendant la copie ou la décompression. '
            'Ré-extraire le ZIP (7-Zip ou l’Explorateur Windows), ou relancer l’entraînement '
            '(python scripts/reconstruire_modeles.py).')


def charger(chemin):
    """Vérifie l'empreinte, charge et reconstruit les modèles XGBoost."""
    verifier(chemin)
    verifier_xgboost()
    try:
        return depuis_portable(joblib.load(chemin))
    except ModeleAltere:
        raise
    except Exception as err:
        raise ModeleAltere(
            f'Impossible de charger {chemin} ({type(err).__name__} : {err}). '
            'Vérifier les versions installées (pip install -r requirements.txt) ou '
            'relancer l’entraînement (python scripts/reconstruire_modeles.py).') from err


def ecrire_provenance(chemin_json, modele, donnees, script, **details):
    """Enregistre ce qui a produit un modèle : empreintes du modèle, des données et du script,
    versions des bibliothèques et date. Écrit par le script d'entraînement lui-même."""
    import datetime
    import platform
    import sys
    versions = {}
    for nom in ['numpy', 'pandas', 'sklearn', 'xgboost', 'joblib']:
        try:
            versions[nom] = __import__(nom).__version__
        except Exception:  # pragma: no cover
            pass
    contenu = {
        'modele': str(modele), 'modele_sha256': empreinte(modele),
        'donnees_sha256': {str(f): empreinte(f) for f in donnees},
        'script': str(script), 'script_sha256': empreinte(script),
        'genere_le': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
        'python': sys.version.split()[0], 'systeme': platform.platform(), 'versions': versions, **details}
    Path(chemin_json).write_text(json.dumps(contenu, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return contenu
