"""
Agent Calibrateur — Projet 31 (Zineb)

Rôle : corriger les mesures des capteurs bas coût, noter leur fiabilité de 0 à 1,
et décider pour chaque capteur : le garder, le recalibrer ou l'exclure.

Pourquoi corriger ? Les capteurs optiques bas coût surestiment la pollution,
surtout quand l'air est humide (les gouttelettes d'eau sont comptées comme des
particules), et ils dérivent en vieillissant. La station officielle voisine sert
de référence.

Deux temps :
1. HORS LIGNE (`entrainer`) : on apprend une correction par capteur sur la période
   d'entraînement et on choisit automatiquement la meilleure méthode.
2. EN LIGNE (`run`) : à chaque cycle, on corrige la fenêtre reçue du Collecteur,
   on calcule la fiabilité et on prend les décisions.
"""
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

SEUIL_FIABILITE = 0.5      # sous 0,5 : le capteur n'est pas digne de confiance
ERREUR_MAX = 0.6           # erreur relative médiane à laquelle la fiabilité tombe à 0
HEURES_SCORE = 48          # fenêtre utilisée pour noter la fiabilité
HEURES_BIAIS = 24          # fenêtre utilisée pour mesurer le biais (capteur / station)
BIAIS_NORMAL = (0.87, 1.15)   # biais propre toléré sans action (99 % des cas normaux)
BIAIS_DERIVE = (0.83, 1.20)   # au-delà, deux cycles de suite : dérive -> recalibration
BIAIS_PANNE = (0.71, 1.40)    # au-delà : panne -> exclusion immédiate
CORRECTION_MAX = (0.67, 1.50) # correction cumulée maximale avant de demander une maintenance
STABILITE_MAX = 0.10          # écart toléré entre les deux moitiés de 48 h pour dire « biais stable »

METHODES = ["aucune", "lineaire_simple", "lineaire_humidite", "xgboost"]


def variables(df):
    """Variables d'entrée. `hygro` traduit l'effet de l'humidité sur un capteur optique :
    il grandit très vite quand l'humidité approche 100 %."""
    rh = (df["humidity"] / 100).clip(0, 0.95)
    X = pd.DataFrame({
        "pm25_raw": df["pm25_raw"],
        "hygro": df["pm25_raw"] * rh ** 2 / (1 - rh),
        "humidity": df["humidity"],
        "temperature": df["temperature"],
        "hour": df["timestamp"].dt.hour,
        "month": df["timestamp"].dt.month,
    }, index=df.index)
    return X


COLONNES = {
    "lineaire_simple": ["pm25_raw"],
    "lineaire_humidite": ["pm25_raw", "hygro", "humidity", "temperature"],
    "xgboost": ["pm25_raw", "hygro", "humidity", "temperature", "hour", "month"],
}


def filtre_robuste(df):
    """Retire de l'entraînement les heures où le capteur s'écarte anormalement de la
    station (pannes, valeurs bloquées), sans utiliser la vérité de la simulation."""
    r = np.log((df["pm25_raw"] + 1) / (df["pm25"] + 1))
    ecart = (r - r.median()).abs()
    return df[ecart < 4 * 1.4826 * ecart.median()]


def nouveau_modele(methode):
    if methode == "xgboost":
        return XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.9, random_state=42)
    return LinearRegression()


def scores(y, p):
    e = p - y
    return {"MAE": round(float(np.abs(e).mean()), 2), "RMSE": round(float(np.sqrt((e ** 2).mean())), 2),
            "R2": round(float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), 3)}


@dataclass
class AgentCalibrateur:
    methode: str = None
    modeles: dict = field(default_factory=dict)          # un modèle par capteur
    corrections: dict = field(default_factory=dict)      # mémoire : facteur de recalibration par capteur
    exclus: dict = field(default_factory=dict)           # mémoire : capteurs exclus -> raison ("panne" ou "fiabilité")
    suspects: dict = field(default_factory=dict)         # mémoire : nombre de cycles de suite avec une dérive
    comparaison: dict = field(default_factory=dict)      # résultats de validation des méthodes

    # ============================================================ HORS LIGNE
    def entrainer(self, paires, debut_validation="2015-09-01", forcer_methode=None):
        """`paires` = mesures bas coût jointes à la station voisine (colonne pm25).
        On compare les méthodes sur les 6 derniers mois de l'entraînement,
        on garde la meilleure, puis on la ré-entraîne sur tout l'entraînement."""
        train = paires[(paires.split == "train") & paires.pm25_raw.notna()]
        app = train[train.timestamp < debut_validation]
        val = train[train.timestamp >= debut_validation]
        for m in METHODES:
            preds, vrais = [], []
            for cid, g in app.groupby("sensor_id"):
                v = val[val.sensor_id == cid]
                if m == "aucune":
                    p = v["pm25_raw"].values
                else:
                    g = filtre_robuste(g)
                    mod = nouveau_modele(m).fit(variables(g)[COLONNES[m]], g["pm25"])
                    p = mod.predict(variables(v)[COLONNES[m]])
                preds.append(np.clip(p, 0, None)); vrais.append(v["pm25"].values)
            self.comparaison[m] = scores(np.concatenate(vrais), np.concatenate(preds))
        # Décision automatique : la méthode avec la plus petite erreur moyenne
        self.methode = forcer_methode or min(self.comparaison, key=lambda k: self.comparaison[k]["MAE"])
        if self.methode == "aucune":
            return self
        for cid, g in train.groupby("sensor_id"):
            g = filtre_robuste(g)
            self.modeles[cid] = nouveau_modele(self.methode).fit(variables(g)[COLONNES[self.methode]], g["pm25"])
        return self

    def sauver(self, chemin):
        joblib.dump({"methode": self.methode, "modeles": self.modeles, "comparaison": self.comparaison}, chemin)

    @classmethod
    def charger(cls, chemin):
        d = joblib.load(chemin)
        return cls(methode=d["methode"], modeles=d["modeles"], comparaison=d["comparaison"])

    # ============================================================ OUTILS
    def corriger(self, lc, avec_recal=True):
        """Outil 1 : applique la correction. Renvoie pm25_cal aligné sur `lc`."""
        methode = self.methode
        out = pd.Series(np.nan, index=lc.index)
        ok = lc["pm25_raw"].notna()
        for cid, g in lc[ok].groupby("sensor_id"):
            if methode == "aucune":
                p = g["pm25_raw"].values
            else:
                p = self.modeles[cid].predict(variables(g)[COLONNES[methode]])
            if avec_recal:
                p = p * self.corrections.get(cid, 1.0)
            out.loc[g.index] = np.clip(p, 0, None)
        return out.round(1)

    @staticmethod
    def fiabilite(cal, ref, raw):
        """Outil 2 : score de 0 à 1 sur les dernières heures.
        Erreur relative médiane face à la station : 0 -> score 1 ; 0,6 ou plus -> score 0.
        Un capteur bloqué (même valeur brute 6 h de suite) reçoit 0."""
        cal, ref, raw = cal.tail(HEURES_SCORE), ref.tail(HEURES_SCORE), raw.tail(HEURES_SCORE)
        if cal.notna().sum() < 12:
            return None, "pas assez de mesures"
        fin = raw.dropna().tail(6)
        if len(fin) == 6 and fin.nunique() == 1:
            return 0.0, "valeur bloquée"
        err = ((cal - ref).abs() / ref.clip(lower=10)).median()
        return round(float(np.clip(1 - err / ERREUR_MAX, 0, 1)), 2), f"erreur relative médiane {err:.0%}"

    @staticmethod
    def biais(cal, ref):
        """Outil 3 : biais du capteur = médiane du rapport capteur / station sur 24 h,
        et stabilité = le biais est-il le même sur les 24 h d'avant ?
        Une dérive lente donne un biais STABLE ; une panne brutale, un biais qui saute."""
        def rapport(c, r):
            ok = c.notna() & (c > 5)
            return None if ok.sum() < 8 else float(np.exp(np.log(c[ok] / r[ok].clip(lower=5)).median()))
        recent = rapport(cal.tail(HEURES_BIAIS), ref.tail(HEURES_BIAIS))
        avant = rapport(cal.tail(2 * HEURES_BIAIS).head(HEURES_BIAIS), ref.tail(2 * HEURES_BIAIS).head(HEURES_BIAIS))
        stable = (recent is not None and avant is not None and abs(np.log(recent / avant)) < STABILITE_MAX)
        return recent, stable

    def reinitialiser(self):
        """Efface la mémoire (corrections et exclusions), par exemple entre deux démos."""
        self.corrections.clear(); self.exclus.clear(); self.suspects.clear()

    # ============================================================ EN LIGNE
    def run(self, etat):
        heure = str(etat["heure"])
        journal = etat.setdefault("journal", [])
        lc = etat["fenetre_lc"].copy()
        ref = etat["fenetre_ref"][["timestamp", "station", "pm25"]]
        lc = lc.merge(ref, left_on=["timestamp", "station_ref"], right_on=["timestamp", "station"], how="left")
        lc = lc.drop(columns="station").sort_values(["sensor_id", "timestamp"]).reset_index(drop=True)
        lc["pm25_cal"] = self.corriger(lc)

        fiab, alertes = {}, 0

        def note(decision, cid, raison):
            journal.append({"heure": heure, "agent": "Calibrateur", "decision": decision, "capteur": cid, "raison": raison})

        # Passe 1 : mesurer la fiabilité et le biais de chaque capteur
        mesures = {}
        for cid, g in lc.groupby("sensor_id"):
            score, detail = self.fiabilite(g["pm25_cal"], g["pm25"], g["pm25_raw"])
            b, stable = self.biais(g["pm25_cal"], g["pm25"])
            mesures[cid] = (g, score, detail, b, stable)
            fiab[cid] = score

        # Passe 2 : décider. Si TOUS les capteurs dévient ensemble, c'est la météo (humidité
        # extrême, poussières) et non un capteur défaillant : on compare donc chaque capteur
        # aux autres (biais relatif) avant de parler de dérive ou de panne.
        biais_ok = {c: m[3] for c, m in mesures.items() if m[3] is not None and m[1] is not None
                    and m[2] != "valeur bloquée"}
        for cid, (g, score, detail, b, stable) in mesures.items():
            if score is None:
                note("pas de note", cid, detail); alertes += 1; continue
            if detail == "valeur bloquée":
                note("exclusion" if cid not in self.exclus else "exclusion maintenue", cid,
                     "valeur bloquée : maintenance nécessaire")
                self.exclus[cid] = "panne"; alertes += 1; continue
            if b is None:
                note("pas de note", cid, "pas assez de mesures pour le biais"); alertes += 1; continue
            autres = [v for c, v in biais_ok.items() if c != cid]
            commun = float(np.median(autres)) if len(autres) >= 2 else 1.0
            br = b / commun                     # biais propre au capteur
            meteo = abs(np.log(commun)) > np.log(1.15)

            # Cas 1 : panne -> exclusion immédiate (jamais de recalibration sur une panne)
            if not (BIAIS_PANNE[0] <= br <= BIAIS_PANNE[1]):
                note("exclusion" if cid not in self.exclus else "exclusion maintenue", cid,
                     f"biais propre x{br:.2f} hors de [{BIAIS_PANNE[0]} ; {BIAIS_PANNE[1]}] : panne probable")
                self.exclus[cid] = "panne"; self.suspects.pop(cid, None); alertes += 1; continue

            # Cas 2 : le capteur se comporte comme les autres
            if BIAIS_NORMAL[0] <= br <= BIAIS_NORMAL[1]:
                self.suspects.pop(cid, None)
                if score >= SEUIL_FIABILITE or meteo:
                    if cid in self.exclus:
                        del self.exclus[cid]; alertes += 1
                        note("réintégration", cid, f"fiabilité {score}, biais propre x{br:.2f} : le capteur se comporte de nouveau normalement")
                    elif score < SEUIL_FIABILITE:
                        alertes += 1
                        note("surveillance", cid, f"fiabilité {score} mais tous les capteurs dévient ensemble "
                                                  f"(x{commun:.2f}) : effet météo, aucune correction")
                    continue

            alertes += 1
            # Cas 3 : dérive propre nette, stable, vue deux cycles de suite -> recalibration
            derive = not (BIAIS_DERIVE[0] <= br <= BIAIS_DERIVE[1])
            if derive and stable and self.exclus.get(cid) != "panne":
                self.suspects[cid] = self.suspects.get(cid, 0) + 1
                if self.suspects[cid] >= 2:
                    k = 1 / br
                    total = self.corrections.get(cid, 1.0) * k
                    cal2 = g["pm25_cal"] * k
                    score2, _ = self.fiabilite(cal2, g["pm25"], g["pm25_raw"])
                    if not (CORRECTION_MAX[0] <= total <= CORRECTION_MAX[1]):
                        note("exclusion", cid, f"correction cumulée x{total:.2f} trop forte : maintenance nécessaire")
                        self.exclus[cid] = "panne"; continue
                    if score2 is not None and score2 >= max(SEUIL_FIABILITE, score + 0.05):
                        self.corrections[cid] = round(total, 3)
                        lc.loc[g.index, "pm25_cal"] = cal2.round(1)
                        fiab[cid] = score2
                        self.exclus.pop(cid, None); self.suspects.pop(cid, None)
                        note("recalibration", cid, f"dérive propre x{br:.2f} confirmée sur 2 cycles : facteur x{k:.2f} appliqué, "
                                                   f"fiabilité {score} -> {score2}")
                        continue
                else:
                    note("surveillance", cid, f"dérive propre x{br:.2f} : à confirmer au prochain cycle avant de recalibrer")
                    if score < SEUIL_FIABILITE:
                        self.exclus.setdefault(cid, "fiabilité")
                    continue
            else:
                self.suspects.pop(cid, None)
            # Cas 4 : fiabilité basse sans explication -> exclusion ; sinon on surveille
            if score < SEUIL_FIABILITE:
                note("exclusion" if cid not in self.exclus else "exclusion maintenue", cid,
                     f"fiabilité {score} ({detail}), biais propre x{br:.2f}")
                self.exclus.setdefault(cid, "fiabilité")
            else:
                note("surveillance", cid, f"biais propre x{br:.2f} {'stable' if stable else 'en train de changer'}, "
                                          f"fiabilité {score} : on attend le prochain cycle")

        if alertes == 0:
            journal.append({"heure": heure, "agent": "Calibrateur", "decision": "ok",
                            "raison": "fiabilités : " + ", ".join(f"{c} {s}" for c, s in fiab.items())})
        for cid in list(self.exclus):
            lc.loc[lc.sensor_id == cid, "pm25_cal"] = np.nan   # un capteur exclu ne transmet rien

        lc["reliability"] = lc["sensor_id"].map(fiab)
        etat.update({"lc_calibre": lc, "fiabilite": fiab, "capteurs_exclus": sorted(self.exclus),
                     "corrections": dict(self.corrections)})
        return etat
