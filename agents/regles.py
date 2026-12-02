"""
Règles communes à tous les agents (Projet 31).
Le Recommandeur s'en sert pour fixer le niveau de risque ; le Critique s'en sert
pour vérifier, de façon indépendante, que le conseil annonce le bon niveau.

Seuils inspirés de la grille chinoise de l'indice de qualité de l'air (PM2.5, µg/m³).
"""

NIVEAUX = [  # (nom, borne basse incluse, borne haute exclue)
    ("faible", 0, 35),
    ("modéré", 35, 75),
    ("élevé", 75, 150),
    ("très élevé", 150, float("inf")),
]
ORDRE = {nom: i for i, (nom, _, _) in enumerate(NIVEAUX)}
SEUILS_CONNUS = {24, 48, 35, 75, 150}   # nombres qu'un conseil a le droit de citer sans les tirer des prévisions


def niveau_de(pm25):
    for nom, bas, haut in NIVEAUX:
        if bas <= pm25 < haut:
            return nom
    return "très élevé"


def resume_previsions(previsions, horizon=24):
    """Chiffres clés de la prévision à +24 h : médiane de la ville, station la plus touchée."""
    p = previsions[previsions.horizon_h == horizon]
    i = p.pm25_pred.idxmax()
    return {
        "horizon_h": horizon,
        "pm25_ville": round(float(p.pm25_pred.median()), 1),
        "pm25_max": round(float(p.pm25_pred.max()), 1),
        "station_max": str(p.loc[i, "station"]),
        "stations_en_pic": sorted(p.loc[p.pm25_pred >= 75, "station"].tolist()),
        "niveau": niveau_de(float(p.pm25_pred.median())),
    }
