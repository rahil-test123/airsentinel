"""
Projet 31 — Lancement du système multi-agents

Un seul cycle (avec validation humaine dans le terminal si le risque est très élevé) :
    python main.py --heure "2016-12-20 12:00"

Rejouer une période, un cycle toutes les 6 heures (sorties dans outputs/) :
    python main.py --debut 2016-06-01 --fin 2016-06-30 --pas 6

Expérience E5 (système avec boucles contre pipeline linéaire, sur l'année de test) :
    python main.py --e5
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from agents.critique import AgentCritique
from superviseur import Superviseur


def valider_dans_le_terminal(conseil):
    print("\n*** RISQUE TRÈS ÉLEVÉ : validation humaine requise ***")
    print("  ", conseil["texte_public"]); print("  ", conseil["texte_sensibles"])
    return input("Publier ce conseil ? (o/n) ").strip().lower().startswith("o")


def afficher(etat):
    for e in etat["journal"]:
        cap = f" [{e['capteur']}]" if "capteur" in e else ""
        print(f"  {e['agent']:<14} {e['decision']:<20}{cap} {e['raison']}")
    c = etat.get("conseil_publie")
    print(f"\n  Statut : {etat['statut']}")
    if c:
        print(f"  Conseil publié ({c['niveau']}) : {c['texte_public']}\n  Personnes sensibles : {c['texte_sensibles']}")


def injecter_derive(sup, capteur="LC_Wanliu", debut="2016-09-20", jours=10, ampleur=0.30):
    """Test de robustesse : le capteur surestime progressivement (vieillissement)."""
    lc = sup.collecteur.lc
    m = lc.sensor_id == capteur
    avance = ((lc.timestamp - pd.Timestamp(debut)) / pd.Timedelta(days=jours)).clip(0, 1)
    lc.loc[m, "pm25_raw"] = lc.loc[m, "pm25_raw"] * (1 + ampleur * avance[m])


def rejouer(sup, debut, fin, pas, dossier="outputs", taux_erreur_conseil=0.0, graine=0, afficher_progres=True):
    os.makedirs(dossier, exist_ok=True)
    rng = np.random.default_rng(graine)
    verite = sup.collecteur.ref.set_index(["timestamp", "station"])["pm25"]
    critique_independante = AgentCritique()
    heures = pd.date_range(debut, fin, freq=f"{pas}h")
    cycles, journal = [], []
    t0 = time.time()
    for i, h in enumerate(heures):
        erreur = bool(rng.random() < taux_erreur_conseil)
        e = sup.cycle(h, injecter_erreur_conseil=erreur)
        journal += [{**j, "cycle": i} for j in e["journal"]]
        cap = e["capteurs"].copy()
        cap["vrai"] = [verite.get((h, s), np.nan) for s in cap.station_ref]
        publies = cap[cap.pm25_cal.notna()]
        err = (publies.pm25_cal - publies.vrai).abs()
        c = e.get("conseil_publie")
        faux = None
        if c is not None and c.get("version") != "repli":   # vérification indépendante a posteriori
            faux = bool(critique_independante.verifier_conseil(c, e["previsions"]))
        cycles.append({"heure": h, "statut": e["statut"], "niveau": c["niveau"] if c else None,
                       "erreur_injectee": erreur, "conseil_faux_publie": faux,
                       "redactions": e.get("essais_conseil", 0),
                       "capteurs_exclus": len(e.get("capteurs_exclus", [])),
                       "valeurs_capteurs_publiees": len(publies),
                       "erreur_capteurs_moy": float(err.mean()) if len(err) else np.nan,
                       "valeurs_capteurs_tres_fausses": int((err > 0.5 * publies.vrai.clip(lower=10)).sum()),
                       "pm25_prevu_ville": float(e["previsions"].query("horizon_h == 24").pm25_pred.median())})
        if afficher_progres and (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(heures)} cycles ({time.time() - t0:.0f} s)")
    pd.DataFrame(cycles).to_csv(f"{dossier}/cycles.csv", index=False)
    with open(f"{dossier}/journal.jsonl", "w", encoding="utf-8") as f:
        for j in journal:
            f.write(json.dumps(j, ensure_ascii=False, default=str) + "\n")
    return pd.DataFrame(cycles), journal, time.time() - t0


def experience_e5():
    """Même données, mêmes pannes, même taux d'erreur du Recommandeur (20 %) :
    seule différence, la présence des boucles (Calibrateur juge, Critique relit)."""
    res = {}
    for nom, boucles in [("sans_boucles", False), ("avec_boucles", True)]:
        print(f"\n{nom} ...")
        sup = Superviseur(avec_boucles=boucles)
        injecter_derive(sup)
        cyc, jour, duree = rejouer(sup, "2016-03-01", "2017-02-28 18:00", 6, dossier=f"outputs/E5_{nom}",
                                   taux_erreur_conseil=0.20, graine=1)
        dec = pd.Series([j["decision"] for j in jour]).value_counts()
        res[nom] = {
            "cycles": len(cyc),
            "erreur_moyenne_valeurs_capteurs_publiees": round(float(cyc.erreur_capteurs_moy.mean()), 2),
            "valeurs_capteurs_tres_fausses_publiees": int(cyc.valeurs_capteurs_tres_fausses.sum()),
            "erreurs_injectees_dans_les_conseils": int(cyc.erreur_injectee.sum()),
            "conseils_faux_publies": int(cyc.conseil_faux_publie.fillna(False).sum()),
            "redactions_par_cycle": round(float(cyc.redactions.mean()), 2),
            "exclusions": int(dec.get("exclusion", 0)), "recalibrations": int(dec.get("recalibration", 0)),
            "reintegrations": int(dec.get("réintégration", 0)),
            "rejets_du_critique": int(sum(v for k, v in dec.items() if str(k).startswith("rejet"))),
            "validations_humaines": int(dec.get("validation humaine", 0)),
            "duree_par_cycle_ms": round(1000 * duree / len(cyc), 1),
        }
        print(json.dumps(res[nom], ensure_ascii=False, indent=1))
    os.makedirs("resultats", exist_ok=True)
    json.dump(res, open("resultats/E5_boucles.json", "w"), ensure_ascii=False, indent=2)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--heure"); p.add_argument("--debut"); p.add_argument("--fin")
    p.add_argument("--pas", type=int, default=6)
    p.add_argument("--e5", action="store_true")
    p.add_argument("--erreur-conseil", action="store_true", help="le Recommandeur se trompe exprès au 1er essai")
    a = p.parse_args()
    if a.e5:
        experience_e5()
    elif a.heure:
        sup = Superviseur(demander_validation=valider_dans_le_terminal)
        afficher(sup.cycle(a.heure, injecter_erreur_conseil=a.erreur_conseil))
    elif a.debut and a.fin:
        sup = Superviseur()
        cyc, _, d = rejouer(sup, a.debut, a.fin, a.pas)
        print(f"{len(cyc)} cycles en {d:.0f} s. Résultats : outputs/cycles.csv et outputs/journal.jsonl")
        print(cyc.statut.value_counts().to_string())
    else:
        p.print_help()
