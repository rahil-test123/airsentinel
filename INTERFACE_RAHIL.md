# Projet 31 — Comment brancher les agents de Rahil

**À coller au début de la conversation avec ton IA.**

Le Superviseur (LangGraph) appelle chaque agent avec un **état partagé** : un dictionnaire Python. Chaque agent lit ce dont il a besoin, ajoute son résultat et renvoie l'état. Tes deux agents doivent respecter exactement le format ci-dessous. Tant que c'est le cas, ils se branchent sans rien changer au reste.

Des versions provisoires existent déjà dans `agents/previsionniste.py` et `agents/recommandeur.py`. Tu les **remplaces** par les tiennes, en gardant le même nom de fichier, de classe et de méthode.

---

## 1. Agent Prévisionniste — `agents/previsionniste.py`

```python
import joblib
import pandas as pd

class AgentPrevisionniste:
    nom = "Prévisionniste (XGBoost)"          # texte libre, affiché dans le journal

    def __init__(self):
        self.modele = joblib.load("models/previsionniste.joblib")   # ton modèle entraîné

    def run(self, etat):
        heure = pd.Timestamp(etat["heure"])    # heure courante du cycle
        ref = etat["fenetre_ref"]              # dernières heures des 12 stations (voir ci-dessous)
        # ... calcul des prévisions ...
        etat["previsions"] = previsions        # DataFrame décrit ci-dessous
        etat["journal"].append({"heure": str(heure), "agent": "Prévisionniste",
                                "decision": "prévision", "raison": "12 stations prévues à +24 h et +48 h"})
        return etat
```

**Ce que tu reçois** : `etat["fenetre_ref"]` contient les **72 dernières heures** (parfois plus) des 12 stations, avec **les mêmes colonnes que `reference_clean.csv`**, et jamais de valeur future. Tes variables doivent donc se calculer avec 72 h d'historique au maximum : décalages jusqu'à −48 h et moyenne sur 24 h, c'est bon. S'il te faut plus d'historique, préviens Zineb.

**Ce que tu dois produire** : `etat["previsions"]`, un DataFrame de **24 lignes** (12 stations × 2 horizons) avec ces colonnes :

| Colonne | Contenu |
|---|---|
| `emise_a` | l'heure courante (`heure`) |
| `station` | nom de la station |
| `lat`, `lon` | repris de `fenetre_ref` |
| `horizon_h` | 24 ou 48 |
| `cible` | `heure + horizon_h` heures |
| `pm25_pred` | PM2.5 prévu (µg/m³) |
| `pm25_low`, `pm25_high` | intervalle d'incertitude |
| `peak` | 1 si `pm25_pred` > 75, sinon 0 |

**Le Critique rejettera la prévision si** : une colonne manque, une valeur est vide, `pm25_pred` sort de 0 à 1000, `pm25_low ≤ pm25_pred ≤ pm25_high` n'est pas respecté, l'horizon 24 h manque, ou moins de 10 stations sont prévues.

---

## 2. Agent Recommandeur — `agents/recommandeur.py`

```python
from agents.regles import resume_previsions

class AgentRecommandeur:
    nom = "Recommandeur (LLM)"

    def run(self, etat):
        r = resume_previsions(etat["previsions"])   # niveau, pm25_ville, pm25_max, station_max, stations_en_pic
        essai = etat.get("essais_conseil", 0)
        raisons = etat["critique"]["raisons"] if essai > 0 else []   # pourquoi le Critique a rejeté la version d'avant
        # ... appel au LLM avec r (et raisons, si c'est une réécriture) ...
        etat["conseil"] = {
            "niveau": r["niveau"],          # toujours celui de resume_previsions, jamais recalculé autrement
            "horizon_h": 24,
            "texte_public": "...",          # message grand public
            "texte_sensibles": "...",       # message pour enfants, personnes âgées, asthmatiques
            "version": essai + 1,
            "auteur": self.nom,
        }
        etat["essais_conseil"] = essai + 1
        etat["journal"].append({"heure": str(etat["heure"]), "agent": "Recommandeur",
                                "decision": "conseil rédigé", "raison": f"niveau « {r['niveau']} », version {essai + 1}"})
        return etat
```

**Lors d'une réécriture** (`essai > 0`), donne au LLM la liste `raisons`, par exemple « chiffre 31 qui ne correspond à aucune valeur prévue ». C'est cette boucle que le jury doit voir.

**Le Critique rejettera le conseil si** (à mettre dans le prompt du LLM) :
- le niveau ne correspond pas à `resume_previsions(...)["niveau"]` ;
- un chiffre cité ne vient pas des prévisions (à 15 % près). Seuls sont autorisés en plus 24, 48, 35, 75 et 150 ;
- l'un des deux textes est vide, ou les deux font plus de 600 caractères au total ;
- il contient du vocabulaire médical : diagnostic, traitement, médicament, guérir, ordonnance, prescrire ;
- le niveau est « élevé » ou « très élevé » sans action concrète : évitez, limitez, réduisez, fermez, restez ou portez.

**Pour la démo** : garde le petit bloc de la version provisoire qui se trompe exprès au premier essai quand `etat.get("injecter_erreur_conseil")` est vrai. C'est lui qui permet de montrer le Critique en action.

**Clé du LLM** : dans un fichier `.env`, jamais dans le code ni sur GitHub.

---

## 3. Tester le branchement

```bash
python main.py --heure "2016-04-10 12:00"                    # journée normale
python main.py --heure "2016-04-10 12:00" --erreur-conseil   # le Critique doit rejeter puis valider
python main.py --heure "2016-12-20 12:00"                    # risque très élevé : validation humaine
streamlit run app.py                                         # l'interface complète
```

Si le journal affiche « Critique · validé » puis « Superviseur · publication », c'est branché.
