"""Protocole d'évaluation v3 : sélection sur plusieurs saisons et intervalles par niveau.

- Sélection : 5 plis successifs de 3 mois (hiver, printemps, été, automne, hiver), chacun
  prédit par un modèle entraîné uniquement sur le passé qui le précède (origine glissante).
  Le modèle retenu est celui dont l'erreur MOYENNE sur les 5 saisons est la plus faible :
  un modèle n'est plus choisi sur deux mois d'hiver seulement.
- Intervalles : les erreurs hors entraînement des 5 plis (une année complète) servent à
  régler un intervalle à 90 % par niveau de pollution prévu (conformal « par classe ») :
  l'incertitude est plus large quand la pollution prévue est forte.
- Modèle final : ré-entraîné sur toute la période d'entraînement, puis testé une seule fois
  sur mars 2016 - février 2017.
"""
import numpy as np
import pandas as pd

PLIS = [('hiver 2014-15', '2014-12-01', '2015-03-01'),
        ('printemps 2015', '2015-03-01', '2015-06-01'),
        ('ete 2015', '2015-06-01', '2015-09-01'),
        ('automne 2015', '2015-09-01', '2015-12-01'),
        ('hiver 2015-16', '2015-12-01', '2016-03-01')]
FIN_ENTRAINEMENT = '2016-03-01'
CLASSES = 3   # nombre de classes de niveau prévu pour les intervalles


def masques_plis(d, valide):
    """Pour chaque pli : origines d'apprentissage (cible +48 avant le début du pli)
    et origines évaluées (dans le pli, cible +48 avant sa fin). Purge de 48 h incluse."""
    out = []
    for nom, debut, fin in PLIS:
        debut, fin = pd.Timestamp(debut), pd.Timestamp(fin)
        fit = valide & d.split.eq('train') & d.target_time_48.lt(debut)
        ev = valide & d.timestamp.ge(debut) & d.target_time_48.lt(fin) & d.split.eq('train')
        out.append((nom, fit, ev))
    return out


def masque_final(d, valide):
    return valide & d.split.eq('train') & d.target_time_48.lt(pd.Timestamp(FIN_ENTRAINEMENT))


def quantile_fini(residus, couverture=.90):
    r = np.sort(np.abs(np.asarray(residus)))
    if not len(r):
        raise ValueError('Calibration vide')
    rang = min(int(np.ceil((len(r) + 1) * couverture)), len(r)) - 1
    return float(r[rang])


def intervalles_par_classe(pred_oof, y_oof, couverture=.90, classes=CLASSES):
    """Bornes de classes = quantiles des prévisions hors entraînement ; un rayon par classe."""
    pred_oof, y_oof = np.asarray(pred_oof), np.asarray(y_oof)
    bornes = np.quantile(pred_oof, np.linspace(0, 1, classes + 1)[1:-1]).tolist()
    k = np.digitize(pred_oof, bornes)
    rayons = [quantile_fini(y_oof[k == i] - pred_oof[k == i], couverture) for i in range(classes)]
    return {'bornes': [float(b) for b in bornes], 'rayons': rayons, 'n': int(len(pred_oof)),
            'n_par_classe': [int((k == i).sum()) for i in range(classes)]}


def appliquer_intervalles(pred, regle):
    pred = np.asarray(pred, dtype=float)
    if isinstance(regle, (int, float)):
        rayon = np.full(len(pred), float(regle))
    else:
        rayon = np.asarray(regle['rayons'])[np.digitize(pred, regle['bornes'])]
    return np.clip(pred - rayon, 0, 1000), np.clip(pred + rayon, 0, 1000)
