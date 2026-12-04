"""Aligne les documents et notebooks sur le nettoyage causal v2."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    audit=json.loads((ROOT/'resultats/audit_nettoyage_causal.json').read_text(encoding='utf-8'))
    p=ROOT/'LISEZMOI.md';s=p.read_text(encoding='utf-8')
    s=s.replace('0 mesuré · 1 interpolation ≤ 3 h · 2 estimation spatiale · 3 interpolation longue',
                '0 mesuré · 1 estimation spatiale à t · 2 dernière valeur connue')
    marker='3. **Valeurs manquantes complétées**' if '3. **Valeurs manquantes complétées**' in s else '3. **Complétion causale**'
    a=s.index(marker);b=s.index('5. **Variables ajoutées**',a)
    text='3. **Complétion causale** : estimation spatiale à la même heure, ajustée sur les 30 jours strictement précédents; puis dernière valeur connue. Aucun futur. La météo signée utilise un écart additif et conserve les températures négatives. Les estimations hors plages fixes sont rejetées. Sans source à t ni passé connu, le script signale une impossibilité au lieu de fabriquer une valeur.\n'
    text+='4. **Test apparié de complétion** : mêmes observations masquées avant calcul des paramètres, 24 trous par station et par durée. '
    text+=' ; '.join(f"trous de {h} h : ancienne méthode MAE {v['methodes']['ancienne']['MAE']:.2f}, méthode causale MAE {v['methodes']['causale']['MAE']:.2f} µg/m³, R² causal {v['methodes']['causale']['R2']:.3f}" for h,v in audit['completion'].items())+'. Les anciens chiffres 7,4 et 12,9 utilisent un protocole non fourni et ne sont pas directement comparables.\n'
    s=s[:a]+text+s[b:]
    s=s.replace('plus de 4 fois les heures voisines', 'plus de 4 fois la médiane des six heures précédentes')
    s=s.replace('# Projet 31 — Données nettoyées (agent Collecteur, Zineb)', '# Projet 31 — Données nettoyées, version causale v2 (Zineb / Rahil)')
    if '## Vérifier la causalité' not in s:
        s+='\n## Vérifier la causalité\n\n`python scripts/auditer_nettoyage.py` compare les préfixes et perturbe le futur. Résultats dans `resultats/audit_nettoyage_causal.json`. Les 12 CSV UCI bruts sont nécessaires pour régénérer les données. Ils restent inchangés dans `PRSA_Data_20130301-20170228/`. Voir `CORRECTION_NETTOYAGE_CAUSAL.md`.\n'
    p.write_text(s,encoding='utf-8')
    p=ROOT/'LISEZMOI_systeme.md';s=p.read_text(encoding='utf-8')
    banner='> Mise à jour causale du 1er décembre 2026 : les données, modèles et résultats ont été régénérés. Les tableaux E1/E5 de ce document initial décrivent la version historique; les résultats courants sont dans les JSON `resultats/` et dans `CORRECTION_NETTOYAGE_CAUSAL.md`. Les anciens fichiers sont sauvegardés dans `resultats/historique/`. Le code des agents et du Superviseur est inchangé.\n\n'
    if not s.startswith('> Mise à jour causale'):
        p.write_text(banner+s,encoding='utf-8')
    p=ROOT/'scripts/notebooks_rahil.py';s=p.read_text(encoding='utf-8')
    replacements={
        'Aucun nettoyage supplémentaire ni réécriture du CSV.':'Données régénérées avec le nettoyage causal v2; ce notebook ne réécrit pas les données.',
        'Le nettoyage initial utilise un filtre médian centré sur 7 h, des interpolations utilisant des bornes futures, un rapport spatial centré sur 30 jours et parfois un remplissage arrière. Ces opérations ont précédé le découpage. Aucun résultat ne doit être présenté comme une validation prospective parfaitement causale. Une analyse de sensibilité des cibles flag=0 et des historiques PM2.5 entièrement mesurés est prévue en E2; la météo ne possède pas de flags individuels.':
        'Le nettoyage causal v2 utilise uniquement les observations aux heures <=t. Les tests de préfixe et de perturbation future sont enregistrés dans resultats/audit_nettoyage_causal.json. Codes PM2.5 : 0 mesuré, 1 estimation spatiale à t, 2 dernière valeur connue. La complétion reste imparfaite; les analyses sur cibles mesurées et historiques PM2.5 mesurés restent utiles. Les hypothèses de disponibilité à t ne modélisent pas les délais réels de transmission.',
        'Il ne corrige pas les limites du nettoyage amont.':'Le nettoyage amont a également été corrigé et testé par comparaison de préfixes.',
        'Le sous-ensemble sans PM2.5 interpolé n’élimine pas les fuites potentielles dans la météo nettoyée.':'Le sous-ensemble sans PM2.5 complété mesure la sensibilité aux estimations et à la sélection des épisodes; le nettoyage météo est également causal.',
        'Une différence de score peut aussi venir d’une sélection différente des épisodes; elle n’est pas une estimation pure de la fuite.':'Une différence de score peut aussi venir d’une sélection différente des épisodes. La comparaison avant/après utilise donc aussi les mêmes cibles réellement mesurées dans les deux versions.',
    }
    for old,new in replacements.items():
        s=s.replace(old,new)
    p.write_text(s,encoding='utf-8')
    p=ROOT/'README_RAHIL.md';s=p.read_text(encoding='utf-8')
    s=s.replace('branche `feature/rahil-forecasting`','branche `codex/nettoyage-causal` (version antérieure : `feature/rahil-forecasting`)')
    a=s.find('Ne pas relancer `entrainer_calibrateur.py`');b=s.index('## Livrables et protocole',a) if a>=0 else 0
    s=(s[:a]+'''La correction causale du 1er décembre 2026 autorise la régénération des données,
de la calibration et de E5. Les résultats initiaux restent archivés dans
`resultats/historique/` et dans `livrables/projet31_rahil_avant_correction_20261201.zip`.
Pour refaire le pipeline complet après extraction des 12 CSV UCI :

```powershell
.\\.venv\\Scripts\\python nettoyage_donnees.py --entree PRSA_Data_20130301-20170228 --sortie data
.\\.venv\\Scripts\\python verifier_donnees.py --donnees data
.\\.venv\\Scripts\\python scripts\\auditer_nettoyage.py
.\\.venv\\Scripts\\python entrainer_previsionniste.py
.\\.venv\\Scripts\\python entrainer_calibrateur.py
$env:RAHIL_LLM_PROVIDER='disabled'
.\\.venv\\Scripts\\python main.py --e5
Remove-Item Env:RAHIL_LLM_PROVIDER
```

Le mode déterministe de l'expérience annuelle E5 est explicitement signalé;
le Recommandeur LLM réel est testé séparément. `main.py --e5` produit les résultats
annuels courants. La comparaison appariée avant/après est dans
`resultats/comparaison_correction_causale.json` et `CORRECTION_NETTOYAGE_CAUSAL.md`.

'''+s[b:]) if a>=0 else s
    a=s.find('Les scores n\'éliminent pas les fuites possibles du nettoyage initial')
    s=(s[:a]+'''Le nettoyage causal v2 remplace les fenêtres centrées et les remplissages utilisant
le futur par des statistiques strictement passées, des stations à t et la dernière
valeur connue. Les températures négatives sont conservées. Les tests de préfixe
et de perturbation future ont été exécutés sur les données réelles. Les codes
`pm25_flag` sont désormais : 0 mesuré, 1 spatial, 2 dernière valeur connue.
La qualité d'estimation et l'impact sur les modèles sont mesurés séparément;
voir `RAPPORT_QUALITE_CAUSAL.md` et `CORRECTION_NETTOYAGE_CAUSAL.md`.
''') if a>=0 else s
    p.write_text(s,encoding='utf-8')


if __name__=='__main__':
    main()
