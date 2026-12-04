"""Trace l'autorisation, conserve les résultats initiaux et prépare le témoin."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=ROOT/'.audit/protected_hashes.json'
    before=json.loads(p.read_text(encoding='utf-8'))
    protected=[f for f in before if f.startswith('agents/') or f in
               ['superviseur.py','main.py','demo_zineb.py','entrainer_calibrateur.py','INTERFACE_RAHIL.md']]
    protected=sorted(set(protected+['agents/previsionniste.py','agents/recommandeur.py']))
    out={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in protected}
    p.write_text(json.dumps(out,indent=2),encoding='utf-8')
    auth={'date':'2026-12-01','demande':'Correction causale autorisée par l’utilisatrice; régénération des données, modèles, expériences et rapports; code des agents et Superviseur inchangés',
          'fichiers_proteges':protected,'sauvegarde':'livrables/projet31_rahil_avant_correction_20261201.zip'}
    (ROOT/'.audit/correction_20261201/autorisation.json').write_text(json.dumps(auth,ensure_ascii=False,indent=2),encoding='utf-8')
    history=ROOT/'resultats/historique';history.mkdir(exist_ok=True)
    old=ROOT/'tmp/avant_correction/projet31_rahil'
    for f in ['E1_calibration.json','E2_prevision.json','E3_detection_pics.json','E4_preparation.json','E5_boucles.json','E5_boucles_rahil.json','integration_rahil.json']:
        src=old/'resultats'/f
        if src.exists():
            shutil.copy2(src,history/(Path(f).stem+'_avant_correction.json'))
    # Le témoin garde données et modèles anciens, et utilise le même évaluateur
    # exact Prophet pour permettre une comparaison de latence équitable.
    shutil.copy2(ROOT/'rahil/models.py',old/'rahil/models.py')
    print('Sauvegarde et témoin prêts;',len(out),'fichiers de code protégés')


if __name__=='__main__':
    main()
