> Mise à jour causale du 1er décembre 2026 : les données, modèles et résultats ont été régénérés. Les tableaux E1/E5 de ce document initial décrivent la version historique; les résultats courants sont dans les JSON `resultats/` et dans `CORRECTION_NETTOYAGE_CAUSAL.md`. Les anciens fichiers sont sauvegardés dans `resultats/historique/`. Le code des agents et du Superviseur est inchangé.

# Projet 31 — Le système multi-agents complet

## Démarrage rapide

```bash
pip install -r requirements.txt               # Python 3.11 ou plus
python entrainer_calibrateur.py              # entraîne le Calibrateur, expérience E1 (~15 s)
streamlit run app.py                         # l'interface de démonstration
```

Autres commandes :

```bash
python demo_agents.py                                    # les 5 situations du Collecteur et du Calibrateur
python main.py --heure "2016-04-10 12:00"               # un cycle complet dans le terminal
python main.py --heure "2016-04-10 12:00" --erreur-conseil   # montre le Critique qui rejette
python main.py --heure "2016-12-20 12:00"               # risque très élevé : on vous demande de valider
python main.py --debut 2016-06-01 --fin 2016-06-30      # rejoue un mois, un cycle toutes les 6 h
python scripts/experience_e5_complete.py                # expérience E5, cinq capteurs (~15 min)
```

## Les fichiers

| Fichier | Rôle | Auteur |
|---|---|---|
| `nettoyage_donnees.py`, `verifier_donnees.py` | Préparation et contrôle des données | Zineb |
| `agents/collecteur.py` | Agent Collecteur | Zineb |
| `agents/calibrateur.py` | Agent Calibrateur | Zineb |
| `agents/critique.py` | Agent Critique | Zineb |
| `superviseur.py` | Superviseur : le graphe LangGraph | Zineb |
| `agents/regles.py` | Niveaux de risque communs à tous | Zineb |
| `agents/previsionniste.py` | **Provisoire**, à remplacer par la version de Rahil | Rahil |
| `agents/recommandeur.py` | **Provisoire**, à remplacer par la version de Rahil | Rahil |
| `main.py` | Lancement en terminal + expérience E5 | Zineb |
| `app.py` | Interface Streamlit | Zineb |
| `CONTRATS_AGENTS.md` | Format exact que les agents de Rahil doivent respecter | — |

## Comment fonctionne un système agentique ici

Ce n'est pas un modèle affiché dans une application. C'est un **graphe d'agents** (LangGraph). Un **état partagé**, un simple dictionnaire Python, passe d'agent en agent. Chacun y lit ce dont il a besoin et y ajoute son résultat. Le **Superviseur** décide de la suite selon ce qu'il observe :

```
Collecteur → Calibrateur → Superviseur (contrôle des données) → Prévisionniste → Recommandeur → Critique
                                                                     ↑                ↑            │
                                                                     └ prévision ─────┴ conseil ───┤ rejeté
                                                                                                   │
                                  validé, risque très élevé → Validation humaine → Publication ←────┤ validé
                                  trop d'échecs → Repli prudent (message fondé sur les mesures) ←──┘
```

Chaque cycle correspond à une heure. Les données de 2013-2017 sont **rejouées heure par heure** comme si elles arrivaient en direct, et aucun agent ne voit le futur.

## Ce qui rend le système « agentique »

| Propriété | Où elle se voit |
|---|---|
| **Outils** | Chaque agent a ses outils : `lire_fenetre`, `controler_qualite`, `corriger`, `fiabilite`, `biais`, `verifier_conseil`… |
| **Décisions** | Re-collecte, exclusion, recalibration, réintégration, rejet, renvoi, repli |
| **Boucles** | Le Critique renvoie le conseil au Recommandeur (2 réécritures au maximum) ; le Collecteur re-collecte (2 essais au maximum) |
| **Mémoire** | Le Calibrateur garde ses exclusions, ses corrections et ses capteurs suspects d'un cycle à l'autre |
| **Humain dans la boucle** | Un risque très élevé exige une validation avant publication |
| **Traçabilité** | Toute décision est écrite dans le journal, avec sa raison |

## Les agents de Zineb

**Collecteur**
- Plus de 30 % de trous pour un capteur : il **re-collecte** sur une fenêtre deux fois plus longue (2 essais au maximum).
- Aucune mesure depuis 6 h, ou même valeur 6 h de suite : il **signale** le capteur.

**Calibrateur.** Il corrige chaque capteur avec la méthode qu'il a choisie seul sur la validation (régression polynomiale avec humidité et température). Il le note de 0 à 1 et calcule son **biais propre** : son écart à la station, divisé par l'écart moyen des autres capteurs. Ainsi, une journée très humide qui fait dévier tous les capteurs en même temps n'est pas prise pour une panne. Les seuils sont **appris sur la validation** (erreur tolérée 0,383 ; bande normale ×0,89 à ×1,12) ; seule la bande de panne est fixée.

| Situation | Décision |
|---|---|
| Valeur bloquée | **Exclusion** : maintenance nécessaire |
| Biais propre au-delà de ×0,67 ou ×1,50 | **Exclusion** : panne probable (jamais recalibrée) |
| Biais propre normal (×0,89 à ×1,12, appris) | **OK**, ou **réintégration** si le capteur était exclu |
| Tous les capteurs dévient ensemble | **Surveillance** : effet météo, aucune correction |
| Dérive propre nette et stable, vue 2 cycles de suite | **Recalibration** (seulement si la fiabilité s'améliore) |
| Dérive vue une seule fois | **Surveillance** : à confirmer au cycle suivant |
| Fiabilité sous 0,5 sans explication | **Exclusion** |
| Station voisine absente | **Repli** sur la station officielle la plus proche (≤ 15 km) |
| Moins de 3 capteurs comparables | Comparaison limitée à la référence (noté dans le journal) |

L'idée clé : **une dérive lente se corrige, une panne s'exclut, un effet météo s'ignore.**

**Critique.** Il vérifie la prévision : colonnes, valeurs possibles, cohérence de l'intervalle, nombre de stations. Il vérifie aussi le conseil :
- le bon niveau, recalculé indépendamment ;
- aucun chiffre inventé ;
- pas d'avis médical ;
- une action concrète si le risque est élevé.

En cas de rejet, il renvoie la raison au Recommandeur. Une relecture par le LLM local (Ollama) peut s'ajouter en option (`--critique-llm`) ; les règles restent la garantie principale.

**Superviseur**
- Il contrôle les données. Si tous les capteurs bas coût sont exclus, il passe en **mode dégradé** : prévision sur les stations officielles seules.
- Il oriente après le Critique : publication, validation humaine (pause native LangGraph, reprise après redémarrage), renvoi, ou repli prudent.
- Il efface la mémoire des agents en cas de saut dans le temps.

## Résultats

Version finale (3 décembre 2026). Les capteurs suivent la simulation v3 : leur erreur
(humidité au-delà de 35 %, réponse sous-linéaire, température) n'a pas la forme des modèles
du Calibrateur, ce qui évite une évaluation circulaire.

**E1 — Calibration** (4 capteurs, test : mars 2016 – février 2017, hors pannes)

| Méthode | Erreur moyenne | R² |
|---|---|---|
| Aucune correction | 43,8 µg/m³ | 0,15 |
| Linéaire simple | 16,1 µg/m³ | 0,90 |
| Linéaire + humidité | 8,7 µg/m³ | 0,97 |
| **Polynomiale humidité + température (choisie)** | **8,3 µg/m³** | **0,97** |
| XGBoost | 8,3 µg/m³ | 0,97 |

La correction divise l'erreur par 5. Le score de fiabilité repère l'encrassement simulé en 17 h (96,6 % des heures de panne) et le capteur bloqué en 11 h (76,4 %). Les fausses alertes touchent 0,24 % des heures. Sur cinq capteurs, voir `resultats/E1_complet.json` (dont le test sur capteur jamais vu).

**E5 — Les boucles servent-elles ?** Même année de test, cinq capteurs, une dérive de +30 % injectée sur LC_Wanliu, et un Recommandeur qui se trompe 1 fois sur 5 (275 erreurs). Une seule différence : avec ou sans boucles.

| Mesure | Sans boucles | Avec boucles |
|---|---|---|
| Erreur moyenne des valeurs capteurs publiées | 10,5 µg/m³ | **7,5 µg/m³** (−29 %) |
| Valeurs capteurs très fausses publiées (> 50 %) | 226 | **38** (−83 %) |
| Conseils faux publiés | 275 | **0** |
| Rédactions de conseil par cycle | 1,00 | 1,19 |

Le prix des boucles : 19 % de rédactions en plus. En échange, plus aucun conseil faux n'atteint le public. Sur l'année, le Calibrateur a pris 10 exclusions, 10 réintégrations et 15 recalibrations.

## Limites à annoncer vous-mêmes

- Les données sont historiques (2013-2017) et rejouées comme en temps réel. Pour passer en production, il suffit de remplacer la lecture du fichier par l'API OpenAQ dans `lire_fenetre`.
- Les capteurs bas coût, leurs pannes et la dérive de E5 sont **simulés**.
- Les erreurs du Recommandeur dans E5 sont **injectées** pour mesurer l'effet du Critique.
- Chaque capteur bas coût a une station officielle voisine pour se comparer. Si elle manque, le Calibrateur prend la station la plus proche (≤ 15 km) ; au-delà, il ne peut pas vérifier le capteur.
