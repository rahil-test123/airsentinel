"""
Agent Collecteur — Projet 31 (Zineb)

Rôle : à chaque cycle, récupérer les dernières heures de mesures, contrôler leur
qualité et décider s'il faut re-collecter ou signaler un capteur au Superviseur.

Mode « rejeu temps réel » : les données historiques (2013-2017) sont lues heure par
heure, comme si elles arrivaient en direct. L'agent ne voit jamais le futur.
Pour passer en production, seule la méthode `lire_fenetre` changerait (appel à
l'API OpenAQ au lieu de lire le fichier) : le reste de l'agent ne bouge pas.

Le nettoyage lourd (aberrants, trous des stations officielles) est fait une fois
pour toutes par `nettoyage_donnees.py`. Cet agent fait le contrôle EN LIGNE.
"""
from dataclasses import dataclass, field

import pandas as pd

SEUIL_MANQUANTS = 0.30   # au-delà de 30 % d'heures manquantes, la fenêtre est jugée insuffisante
HEURES_BLOQUE = 6        # même valeur 6 h de suite = capteur probablement bloqué
HEURES_HORS_LIGNE = 6    # aucune mesure depuis 6 h = capteur hors ligne
ESSAIS_MAX = 2           # nombre maximal de re-collectes par cycle


@dataclass
class AgentCollecteur:
    dossier: str = "data"
    fenetre_h: int = 72
    ref: pd.DataFrame = field(default=None, repr=False)
    lc: pd.DataFrame = field(default=None, repr=False)

    def __post_init__(self):
        self.ref = pd.read_csv(f"{self.dossier}/reference_clean.csv", parse_dates=["timestamp"])
        self.lc = pd.read_csv(f"{self.dossier}/low_cost_raw.csv", parse_dates=["timestamp"])
        # La colonne sim_fault est la « vérité » de la simulation : l'agent ne doit pas la voir.
        self.verite_pannes = self.lc[["timestamp", "sensor_id", "sim_fault"]].copy()
        self.lc = self.lc.drop(columns=["sim_fault"])

    # ------------------------------------------------------------------ outils
    def lire_fenetre(self, heure, nb_heures):
        """Outil 1 : les `nb_heures` dernières heures jusqu'à `heure` incluse."""
        debut = heure - pd.Timedelta(hours=nb_heures - 1)
        r = self.ref[(self.ref.timestamp >= debut) & (self.ref.timestamp <= heure)]
        l = self.lc[(self.lc.timestamp >= debut) & (self.lc.timestamp <= heure)]
        return r, l

    @staticmethod
    def controler_qualite(lc_fenetre, heure):
        """Outil 2 : taux de trous, capteur bloqué, capteur hors ligne, par capteur."""
        rapport = {}
        for cid, g in lc_fenetre.sort_values("timestamp").groupby("sensor_id"):
            v = g["pm25_raw"]
            fin = v.tail(HEURES_BLOQUE)
            derniere = g.loc[v.notna(), "timestamp"].max()
            rapport[cid] = {
                "taux_manquants": round(float(v.isna().mean()), 3),
                "bloque": bool(fin.notna().all() and fin.nunique() == 1),
                "heures_sans_mesure": None if pd.isna(derniere) else int((heure - derniere) / pd.Timedelta(hours=1)),
            }
            rapport[cid]["hors_ligne"] = (rapport[cid]["heures_sans_mesure"] is None
                                          or rapport[cid]["heures_sans_mesure"] >= HEURES_HORS_LIGNE)
        return rapport

    # ------------------------------------------------------------------ agent
    def run(self, etat):
        """Un cycle de l'agent. Lit et met à jour l'état partagé (dictionnaire LangGraph)."""
        heure = pd.Timestamp(etat["heure"])
        journal = etat.setdefault("journal", [])
        nb = self.fenetre_h
        ref, lc = self.lire_fenetre(heure, nb)
        rapport = self.controler_qualite(lc, heure)

        # Décision : re-collecte si un capteur a trop de trous (fenêtre élargie, 2 essais max)
        essai = 0
        while essai < ESSAIS_MAX and any(r["taux_manquants"] > SEUIL_MANQUANTS for r in rapport.values()):
            essai += 1
            nb *= 2
            fautifs = [c for c, r in rapport.items() if r["taux_manquants"] > SEUIL_MANQUANTS]
            journal.append({"heure": str(heure), "agent": "Collecteur", "decision": "re-collecte",
                            "raison": f"trop de trous pour {', '.join(fautifs)} : fenêtre élargie à {nb} h (essai {essai})"})
            ref, lc = self.lire_fenetre(heure, nb)
            rapport = self.controler_qualite(lc, heure)

        a_signaler = {}
        for cid, r in rapport.items():
            if r["hors_ligne"]:
                a_signaler[cid] = f"hors ligne depuis {r['heures_sans_mesure']} h"
            elif r["taux_manquants"] > SEUIL_MANQUANTS:
                a_signaler[cid] = f"données insuffisantes ({r['taux_manquants']:.0%} de trous)"
            elif r["bloque"]:
                a_signaler[cid] = f"valeur identique depuis {HEURES_BLOQUE} h"
        for cid, raison in a_signaler.items():
            journal.append({"heure": str(heure), "agent": "Collecteur", "decision": "signalement",
                            "capteur": cid, "raison": raison})
        if not a_signaler:
            journal.append({"heure": str(heure), "agent": "Collecteur", "decision": "ok",
                            "raison": f"{len(rapport)} capteurs bas coût et {ref.station.nunique()} stations lus sur {nb} h"})

        etat.update({"fenetre_ref": ref, "fenetre_lc": lc, "qualite": rapport,
                     "signalements_collecteur": a_signaler, "essais_recollecte": essai})
        return etat
