"""
Superviseur — Projet 31 (Zineb)

Le Superviseur est un graphe LangGraph. Chaque agent est un nœud ; un ÉTAT PARTAGÉ
(un dictionnaire) passe de nœud en nœud et chaque agent y ajoute son résultat.
Le Superviseur décide de la suite grâce à des arêtes conditionnelles :

    collecteur -> calibrateur -> [contrôle des données] -> prévisionniste -> recommandeur -> critique
                                                              ^                 ^               |
                                                              |  prévision      |  conseil      |
                                                              +---- rejetée ----+--- rejeté ----+
                                                                                                |
                                          validé : niveau très élevé -> validation humaine -> publication
                                          validé : sinon -------------------------------------> publication
                                          trop d'échecs ----------------------------------------> repli prudent

Les agents gardent leur mémoire d'un cycle à l'autre (exclusions, corrections) parce
qu'ils sont créés une seule fois, dans le Superviseur.
"""
from typing import Any, Callable, Optional, TypedDict

import numpy as np
import pandas as pd
import uuid

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agents.calibrateur import AgentCalibrateur
from agents.collecteur import AgentCollecteur
from agents.critique import AgentCritique
from agents.previsionniste import AgentPrevisionniste
from agents.recommandeur import AgentRecommandeur
from agents.regles import niveau_de, resume_previsions

ESSAIS_PREVISION_MAX = 2   # 1 essai + 1 nouvelle tentative
ESSAIS_CONSEIL_MAX = 3     # 1 essai + 2 réécritures


class Etat(TypedDict, total=False):
    heure: Any
    journal: list
    fenetre_ref: Any
    fenetre_lc: Any
    lc_calibre: Any
    fiabilite: dict
    capteurs_exclus: list
    previsions: Any
    conseil: dict
    critique: dict
    essais_prevision: int
    essais_conseil: int
    validation: dict
    conseil_publie: dict
    capteurs: Any
    statut: str
    injecter_erreur_conseil: bool


class Superviseur:
    def __init__(self, dossier="data", modele_calibrateur="models/calibrateur.joblib",
                 avec_boucles=True, demander_validation: Optional[Callable] = None,
                 previsionniste=None, recommandeur=None, checkpointer=None):
        """
        avec_boucles=False : pipeline linéaire sans Critique, sans exclusion ni recalibration
                             (sert de point de comparaison pour l'expérience E5).
        demander_validation : fonction appelée quand le risque est très élevé. Elle reçoit le
                             conseil et renvoie True (validé), False (refusé) ou None (en attente).
                             Si elle est absente, la validation est accordée automatiquement et notée.
        checkpointer : sauvegarde native de LangGraph (par exemple SqliteSaver). Avec elle, la
                             validation humaine devient une vraie PAUSE du graphe (`interrupt`) :
                             le cycle s'arrête, peut être repris plus tard, même après un redémarrage,
                             avec `reprendre(identifiant, True/False)`.
        """
        self.collecteur = AgentCollecteur(dossier)
        self.calibrateur = AgentCalibrateur.charger(modele_calibrateur)
        self.previsionniste = previsionniste or AgentPrevisionniste()
        self.recommandeur = recommandeur or AgentRecommandeur()
        self.critique = AgentCritique()
        self.avec_boucles = avec_boucles
        self.demander_validation = demander_validation
        self.checkpointer = checkpointer
        self.graphe = self._construire()

    # ------------------------------------------------------------------ outils
    @staticmethod
    def _note(etat, decision, raison):
        etat["journal"].append({"heure": str(etat["heure"]), "agent": "Superviseur",
                                "decision": decision, "raison": raison})

    # ------------------------------------------------------------------ nœuds
    def _collecteur(self, etat):
        return self.collecteur.run(etat)

    def _calibrateur(self, etat):
        if self.avec_boucles:
            return self.calibrateur.run(etat)
        # Version sans boucles : on corrige, mais on ne juge pas et on n'exclut rien
        lc = etat["fenetre_lc"].copy()
        lc["pm25_cal"] = self.calibrateur.corriger(lc, avec_recal=False)
        etat.update({"lc_calibre": lc, "capteurs_exclus": [], "fiabilite": {}})
        etat["journal"].append({"heure": str(etat["heure"]), "agent": "Calibrateur", "decision": "correction seule",
                                "raison": "mode sans boucles : aucun contrôle de fiabilité"})
        return etat

    def _controle_donnees(self, etat):
        exclus = etat.get("capteurs_exclus", [])
        n_lc = etat["fenetre_lc"].sensor_id.nunique()
        if exclus and len(exclus) == n_lc:
            self._note(etat, "mode dégradé", "tous les capteurs bas coût sont exclus : prévision sur les stations officielles seules")
        elif exclus:
            self._note(etat, "données acceptées", f"{n_lc - len(exclus)} capteurs bas coût sur {n_lc} retenus, exclus : {', '.join(exclus)}")
        else:
            self._note(etat, "données acceptées", "toutes les sources sont jugées fiables")
        etat["essais_prevision"], etat["essais_conseil"] = 0, 0
        return etat

    def _previsionniste(self, etat):
        etat = self.previsionniste.run(etat)
        etat["essais_prevision"] = etat.get("essais_prevision", 0) + 1
        return etat

    def _recommandeur(self, etat):
        return self.recommandeur.run(etat)

    def _critique(self, etat):
        return self.critique.run(etat)

    def _validation_humaine(self, etat):
        c = etat["conseil"]
        if self.checkpointer is not None and self.demander_validation is not None:
            # Pause native : le graphe s'arrête ici et sa sauvegarde est écrite dans SQLite.
            # À la reprise, `interrupt` renvoie la décision de l'opérateur (True ou False).
            rep = interrupt({"conseil": c, "question": "Publier ce conseil ?"})
            if type(rep) is not bool:
                raise ValueError("Décision booléenne explicite requise")
            statut = "validé" if rep else "refusé"
            etat["validation"] = {"statut": statut, "requise": True}
            self._note(etat, "validation humaine", f"risque très élevé : conseil {statut} par l'opérateur après reprise du graphe")
            return etat
        if self.demander_validation is None:
            etat["validation"] = {"statut": "validé automatiquement", "requise": True}
            self._note(etat, "validation humaine", "risque très élevé : validation accordée automatiquement (mode démo)")
        else:
            rep = self.demander_validation(c)
            statut = {True: "validé", False: "refusé", None: "en attente"}[rep]
            etat["validation"] = {"statut": statut, "requise": True}
            self._note(etat, "validation humaine", f"risque très élevé : conseil {statut} par l'opérateur")
        return etat

    def _publier(self, etat):
        v = etat.get("validation", {})
        if v.get("statut") in ("refusé", "en attente"):
            etat["conseil_publie"], etat["statut"] = None, f"conseil {v['statut']}"
        else:
            etat["conseil_publie"], etat["statut"] = etat["conseil"], "publié"
        self._note(etat, "publication", f"statut : {etat['statut']}")
        etat["capteurs"] = self._etat_capteurs(etat)
        return etat

    def _repli(self, etat):
        """Trop d'échecs : on publie un message prudent fondé sur les MESURES actuelles,
        jamais un conseil non vérifié."""
        ref = etat["fenetre_ref"]
        actuel = ref[ref.timestamp == ref.timestamp.max()].pm25.median()
        niveau = niveau_de(float(actuel))
        etat["conseil_publie"] = {"niveau": niveau, "horizon_h": 0, "version": "repli",
                                  "texte_public": f"Prévision indisponible. Niveau actuel mesuré : {niveau}.",
                                  "texte_sensibles": "Personnes sensibles : suivez les consignes habituelles des autorités.",
                                  "auteur": "Superviseur (repli)"}
        etat["statut"] = "repli"
        self._note(etat, "repli prudent", "trop d'échecs successifs : message fondé sur les mesures actuelles, pas sur la prévision")
        etat["capteurs"] = self._etat_capteurs(etat)
        return etat

    # ------------------------------------------------------------------ décisions
    def _apres_critique(self, etat):
        c = etat["critique"]
        if c["valide"]:
            if etat["conseil"]["niveau"] == "très élevé":
                self._note(etat, "routage", "conseil validé, risque très élevé : passage par la validation humaine")
                return "validation_humaine"
            self._note(etat, "routage", "conseil validé par le Critique : publication")
            return "publier"
        if c["cible"] == "prévision":
            if etat["essais_prevision"] < ESSAIS_PREVISION_MAX:
                self._note(etat, "renvoi", "prévision rejetée : nouvelle tentative du Prévisionniste")
                return "previsionniste"
        elif etat["essais_conseil"] < ESSAIS_CONSEIL_MAX:
            self._note(etat, "renvoi", f"conseil rejeté : réécriture demandée au Recommandeur (essai {etat['essais_conseil'] + 1})")
            return "recommandeur"
        return "repli"

    # ------------------------------------------------------------------ graphe
    def _construire(self):
        g = StateGraph(Etat)
        g.add_node("collecteur", self._collecteur)
        g.add_node("calibrateur", self._calibrateur)
        g.add_node("controle_donnees", self._controle_donnees)
        g.add_node("previsionniste", self._previsionniste)
        g.add_node("recommandeur", self._recommandeur)
        g.add_node("publier", self._publier)
        g.add_edge(START, "collecteur")
        g.add_edge("collecteur", "calibrateur")
        g.add_edge("calibrateur", "controle_donnees")
        g.add_edge("controle_donnees", "previsionniste")
        g.add_edge("previsionniste", "recommandeur")
        if self.avec_boucles:
            g.add_node("critique", self._critique)
            g.add_node("validation_humaine", self._validation_humaine)
            g.add_node("repli", self._repli)
            g.add_edge("recommandeur", "critique")
            g.add_conditional_edges("critique", self._apres_critique, {
                "publier": "publier", "validation_humaine": "validation_humaine",
                "previsionniste": "previsionniste", "recommandeur": "recommandeur", "repli": "repli"})
            g.add_edge("validation_humaine", "publier")
            g.add_edge("repli", END)
        else:
            g.add_edge("recommandeur", "publier")
        g.add_edge("publier", END)
        return g.compile(checkpointer=self.checkpointer)

    # ------------------------------------------------------------------ utilisation
    def cycle(self, heure, **options):
        """Lance un cycle complet pour l'heure donnée et renvoie l'état final."""
        heure = pd.Timestamp(heure)
        etat = {"heure": heure, "journal": [], **options}
        # La mémoire des agents n'a de sens que si les cycles se suivent dans le temps
        precedente = getattr(self, "_derniere_heure", None)
        if precedente is not None and (heure < precedente or heure - precedente > pd.Timedelta(days=7)):
            self.calibrateur.reinitialiser()
            self._note(etat, "mémoire effacée", "saut dans le temps : les exclusions et corrections précédentes ne s'appliquent plus")
        self._derniere_heure = heure
        if self.checkpointer is None:
            return self.graphe.invoke(etat, {"recursion_limit": 50})
        ident = etat.pop("cycle_id", None) or str(uuid.uuid4())
        config = {"recursion_limit": 50, "configurable": {"thread_id": ident}}
        out = self.graphe.invoke(etat, config, durability="exit")
        if "__interrupt__" in out:
            # Le graphe est en pause avant publication : on prépare l'affichage sans publier.
            out = dict(self.graphe.get_state(config).values)
            out["validation"] = {"statut": "en attente", "requise": True}
            out["conseil_publie"], out["statut"] = None, "conseil en attente"
            out["capteurs"] = self._etat_capteurs(out)
            self._note(out, "validation humaine", "risque très élevé : graphe en pause, en attente de la décision de l'opérateur")
        out["cycle_id"] = ident
        return out

    def en_pause(self, ident):
        """Le cycle `ident` est-il arrêté sur la validation humaine ?"""
        if self.checkpointer is None:
            return False
        return bool(self.graphe.get_state({"configurable": {"thread_id": ident}}).next)

    def reprendre(self, ident, approuve):
        """Reprend un cycle en pause avec la décision de l'opérateur (True : publier, False : refuser)."""
        if type(approuve) is not bool:
            raise TypeError("Décision booléenne explicite requise")
        if not self.en_pause(ident):
            raise ValueError("Ce cycle n'est pas en pause")
        config = {"recursion_limit": 50, "configurable": {"thread_id": ident}}
        out = dict(self.graphe.invoke(Command(resume=approuve), config, durability="exit"))
        out["cycle_id"] = ident
        return out

    def _etat_capteurs(self, etat):
        """Dernière valeur et statut de chaque capteur bas coût, pour la carte."""
        lc = etat["lc_calibre"]
        dernier = lc.sort_values("timestamp").groupby("sensor_id").tail(1).copy()
        exclus = set(etat.get("capteurs_exclus", []))
        corr = getattr(self.calibrateur, "corrections", {})

        def statut(cid, cal):
            if cid in exclus:
                return "exclu"
            if pd.isna(cal):
                return "sans mesure"
            if abs(corr.get(cid, 1.0) - 1) > 1e-6:
                return "recalibré"
            return "fiable"
        dernier["statut"] = [statut(c, v) for c, v in zip(dernier.sensor_id, dernier.pm25_cal)]
        dernier["reliability"] = dernier.sensor_id.map(etat.get("fiabilite", {}))
        return dernier[["sensor_id", "station_ref", "lat", "lon", "pm25_raw", "pm25_cal", "reliability", "statut"]]
