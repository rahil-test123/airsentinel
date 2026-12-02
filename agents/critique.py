"""
Agent Critique — Projet 31 (Zineb)

Rôle : relire la prévision et le conseil AVANT diffusion, et les renvoyer à leur
auteur avec la raison du rejet s'ils sont faux. C'est le garde-fou contre un
modèle qui produit une valeur absurde ou un LLM qui invente un chiffre.

Deux niveaux de contrôle :
1. Des règles vérifiables (toujours actives) : elles ne se trompent pas et
   s'expliquent facilement devant un jury.
2. Une relecture par un LLM (optionnelle) : activée seulement si les variables
   d'environnement LLM_API_URL, LLM_API_KEY et LLM_MODEL sont définies
   (n'importe quelle API compatible OpenAI, par exemple Groq).
"""
import json
import os
import re

import requests

from agents.regles import ORDRE, SEUILS_CONNUS, niveau_de, resume_previsions

COLONNES_PREVISION = {"station", "horizon_h", "pm25_pred", "pm25_low", "pm25_high", "peak"}
MOTS_MEDICAUX = ["diagnostic", "traitement", "médicament", "guérir", "ordonnance", "prescri"]
MOTS_ACTION = ["évitez", "limitez", "réduisez", "fermez", "restez", "portez"]
TOLERANCE = 0.15   # un chiffre cité doit être à moins de 15 % d'une valeur réellement prévue


class AgentCritique:
    nom = "Critique"

    # ------------------------------------------------------------ outils
    @staticmethod
    def verifier_prevision(p):
        r = []
        manque = COLONNES_PREVISION - set(p.columns)
        if manque:
            return [f"colonnes manquantes dans la prévision : {sorted(manque)}"]
        if p[list(COLONNES_PREVISION - {'station'})].isna().any().any():
            r.append("valeurs manquantes dans la prévision")
        if not p.pm25_pred.between(0, 1000).all():
            r.append("PM2.5 prévu hors de la plage possible (0 à 1000 µg/m³)")
        if not ((p.pm25_low <= p.pm25_pred) & (p.pm25_pred <= p.pm25_high)).all():
            r.append("intervalle incohérent : la valeur basse doit être ≤ prévision ≤ valeur haute")
        if 24 not in set(p.horizon_h):
            r.append("pas de prévision à +24 h")
        if p.station.nunique() < 10:
            r.append(f"seulement {p.station.nunique()} stations prévues sur 12")
        return r

    @staticmethod
    def verifier_conseil(c, previsions):
        r = []
        resume = resume_previsions(previsions)
        attendu = resume["niveau"]
        if c.get("niveau") != attendu:
            r.append(f"niveau annoncé « {c.get('niveau')} » alors que la prévision donne « {attendu} » "
                     f"(PM2.5 médian prévu {resume['pm25_ville']} µg/m³)")
        texte = f"{c.get('texte_public', '')} {c.get('texte_sensibles', '')}"
        if not c.get("texte_public") or not c.get("texte_sensibles"):
            r.append("il manque le message grand public ou le message pour les personnes sensibles")
        if len(texte) > 600:
            r.append("message trop long (plus de 600 caractères)")
        # Chiffres cités : chacun doit venir des prévisions ou d'un seuil connu
        sans_noms = re.sub(r"PM\s?2[.,]5|PM\s?10|\+?\d+\s?h\b", " ", texte)
        valeurs = previsions[previsions.horizon_h == 24].pm25_pred.tolist() + [resume["pm25_ville"], resume["pm25_max"]]
        for n in re.findall(r"\d+(?:[.,]\d+)?", sans_noms):
            x = float(n.replace(",", "."))
            if x in SEUILS_CONNUS:
                continue
            if not any(abs(x - v) <= TOLERANCE * max(v, 10) for v in valeurs):
                r.append(f"chiffre « {n} » qui ne correspond à aucune valeur prévue")
        bas = texte.lower()
        for m in MOTS_MEDICAUX:
            if m in bas:
                r.append(f"vocabulaire médical interdit (« {m} ») : le système ne donne pas d'avis médical")
        if ORDRE.get(attendu, 0) >= ORDRE["élevé"] and not any(m in bas for m in MOTS_ACTION):
            r.append("pollution élevée mais aucune action concrète conseillée")
        return r

    @staticmethod
    def relecture_llm(conseil, resume):
        """Relecture optionnelle par un LLM. Renvoie (None, message) si elle n'est pas configurée."""
        url, cle, modele = (os.getenv(k) for k in ("LLM_API_URL", "LLM_API_KEY", "LLM_MODEL"))
        if not (url and cle and modele):
            return None, "relecture LLM non configurée"
        consigne = ("Tu vérifies un message d'alerte pollution. Réponds uniquement en JSON "
                    '{"valide": true|false, "raison": "..."}. Le message est-il cohérent avec ces chiffres, '
                    "clair, sans avis médical et sans chiffre inventé ?\n"
                    f"Chiffres : {json.dumps(resume, ensure_ascii=False)}\nMessage : {json.dumps(conseil, ensure_ascii=False)}")
        try:
            rep = requests.post(url, headers={"Authorization": f"Bearer {cle}"}, timeout=20, json={
                "model": modele, "temperature": 0, "messages": [{"role": "user", "content": consigne}]})
            contenu = rep.json()["choices"][0]["message"]["content"]
            avis = json.loads(contenu[contenu.find("{"): contenu.rfind("}") + 1])
            return bool(avis.get("valide")), str(avis.get("raison", ""))
        except Exception as e:  # le LLM ne doit jamais bloquer le système
            return None, f"relecture LLM indisponible ({type(e).__name__})"

    # ------------------------------------------------------------ agent
    def run(self, etat):
        heure = str(etat["heure"])
        raisons_prev = self.verifier_prevision(etat["previsions"])
        if raisons_prev:
            etat["critique"] = {"valide": False, "cible": "prévision", "raisons": raisons_prev}
        else:
            raisons = self.verifier_conseil(etat["conseil"], etat["previsions"])
            avis_llm, msg_llm = (None, "non demandée")
            if not raisons:
                avis_llm, msg_llm = self.relecture_llm(etat["conseil"], resume_previsions(etat["previsions"]))
                if avis_llm is False:
                    raisons.append(f"relecture LLM : {msg_llm}")
            etat["critique"] = {"valide": not raisons, "cible": "conseil" if raisons else None,
                                "raisons": raisons, "relecture_llm": msg_llm}
        c = etat["critique"]
        etat["journal"].append({"heure": heure, "agent": "Critique",
                                "decision": "validé" if c["valide"] else f"rejet ({c['cible']})",
                                "raison": "toutes les vérifications passent" if c["valide"] else "; ".join(c["raisons"])})
        return etat
