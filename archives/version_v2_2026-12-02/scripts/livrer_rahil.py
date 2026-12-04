"""Vérifie les livrables et crée une archive sans environnement ni secrets."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile
import nbformat
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
EXCLUDE={'.git','.venv','.tools','tmp','livrables','__pycache__','.pytest_cache','.ipynb_checkpoints'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def payload():
    for p in ROOT.rglob('*'):
        rel=p.relative_to(ROOT)
        if not p.is_file() or set(rel.parts)&EXCLUDE or p.name=='.env' or p.suffix=='.pyc':
            continue
        if '.audit' in rel.parts and p.name.startswith('ollama_'):
            continue
        if '.audit' in rel.parts and (p.name=='livraison.log' or p.name.startswith('streamlit_')):
            continue
        yield p


def main():
    protected=json.loads((ROOT/'.audit/protected_hashes.json').read_text(encoding='utf-8'))
    bad=[f for f,h in protected.items() if digest(ROOT/f)!=h]
    assert not bad,('Fichiers protégés modifiés',bad)
    originals={}
    for source in ['tmp/archives/systeme/projet31_donnees','tmp/archives/donnees/projet31_donnees']:
        folder=ROOT/source
        for p in folder.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':
                originals.setdefault(p.relative_to(folder).as_posix(),digest(p))
    modified={f:{'original_sha256':h,'final_sha256':digest(ROOT/f)} for f,h in originals.items() if digest(ROOT/f)!=h}
    allowed={'agents/previsionniste.py','agents/recommandeur.py','app.py','requirements.txt',
        'nettoyage_donnees.py','verifier_donnees.py','LISEZMOI.md','LISEZMOI_systeme.md',
        'rapport_qualite_donnees.html','rapport_qualite_donnees.pdf','models/calibrateur.joblib',
        'resultats/E1_calibration.json','resultats/E5_boucles.json'}
    allowed.update(f for f in originals if f.startswith('data/') or f.startswith('figures/'))
    assert set(modified).issubset(allowed),set(modified)-allowed
    notebooks=[]
    for p in (ROOT/'notebooks').glob('*.ipynb'):
        nb=nbformat.read(p,as_version=4);cells=[c for c in nb.cells if c.cell_type=='code']
        errors=[o for c in cells for o in c.outputs if o.output_type=='error']
        assert cells and all(c.execution_count is not None for c in cells) and not errors,p
        notebooks.append({'fichier':p.name,'cellules_executees':len(cells),'erreurs':len(errors)})
    suites=ET.parse(ROOT/'resultats/tests_rahil.xml').getroot().findall('testsuite')
    counts={key:sum(int(s.attrib.get(key,0)) for s in suites) for key in ['tests','failures','errors','skipped']}
    assert counts['failures']==counts['errors']==0 and counts['tests']>0
    forecast=pd.read_csv(ROOT/'forecast.csv')
    assert len(forecast)==24 and forecast.station.nunique()==12 and not forecast.isna().any().any()
    real=json.loads((ROOT/'resultats/llm_reel_rahil.json').read_text(encoding='utf-8'))
    assert 'LLM Ollama' in real['conseil']['auteur'] and real['critique']['valide']
    files=list(payload())
    manifest={'branche':'codex/nettoyage-causal','fichiers_initiaux_modifies':modified,
        'fichiers_initiaux_preserves':len(originals)-len(modified),'fichiers_proteges_verifies':len(protected),
        'fichiers_ajoutes':[p.relative_to(ROOT).as_posix() for p in files if p.relative_to(ROOT).as_posix() not in originals],
        'notebooks':notebooks,'tests':counts,'forecast_lignes':len(forecast),'LLM_reel':real['conseil']['auteur'],
        'exclusions_archive':['.env','.venv','.tools','.git','tmp','caches'],
        'fichiers_sha256':{p.relative_to(ROOT).as_posix():digest(p) for p in files if p.name!='MANIFESTE_LIVRAISON.json'}}
    (ROOT/'MANIFESTE_LIVRAISON.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest['correction_autorisee']=json.loads((ROOT/'.audit/correction_20261201/autorisation.json').read_text(encoding='utf-8'))
    manifest['nettoyage_causal']=json.loads((ROOT/'resultats/audit_nettoyage_causal.json').read_text(encoding='utf-8'))
    (ROOT/'MANIFESTE_LIVRAISON.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    output=ROOT/'livrables/projet31_rahil_causal_v2.zip';output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in payload():
            z.write(p,'projet31_rahil/'+p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        assert not any(n.endswith('/.env') for n in z.namelist())
        for f,h in protected.items():
            assert hashlib.sha256(z.read('projet31_rahil/'+f)).hexdigest()==h,f
    print(json.dumps({'archive':str(output),'taille_Mo':round(output.stat().st_size/1e6,2),'tests':counts,
        'preserves':manifest['fichiers_initiaux_preserves'],'modifies':list(modified)},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
