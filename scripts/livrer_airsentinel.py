"""Archive commune avec manifeste vérifié, sans secrets ni base locale d'utilisateur."""
from pathlib import Path
import hashlib
import json
import zipfile
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
EXCLUDE={'.git','.venv','.tools','tmp','livrables','__pycache__','.pytest_cache','.ipynb_checkpoints','runtime'}


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def payload():
    for p in ROOT.rglob('*'):
        r=p.relative_to(ROOT)
        if not p.is_file() or set(r.parts)&EXCLUDE or p.name=='.env' or p.suffix=='.pyc':continue
        if '.audit' in r.parts:
            # Ne livrer que les preuves et captures de la version finale, pas les brouillons ni la base d'essai.
            if r.as_posix() not in {'.audit/protected_hashes.json','.audit/interface_20261202/accueil.png',
                '.audit/interface_20261202/previsions.png','.audit/finalisation_20261202/pytest_final.log',
                '.audit/finalisation_20261202/validation_reelle.log','.audit/finalisation_20261202/E5_complet.log',
                '.audit/finalisation_20261202/experiences.log','.audit/finalisation_20261202/verification_donnees.log'}:continue
        yield p


def main():
    suites=ET.parse(ROOT/'resultats/tests_finaux.xml').getroot().findall('testsuite')
    counts={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ['tests','failures','errors','skipped']}
    assert counts['tests']>=47 and not counts['failures'] and not counts['errors']
    protected=json.loads((ROOT/'.audit/protected_hashes.json').read_text(encoding='utf-8'))
    assert all(digest(ROOT/f)==h for f,h in protected.items())
    assert (ROOT/'output/video/AirSentinel_demo_3min.mp4').exists()
    files=list(payload())
    manifest={'projet':'AirSentinel','depot':'https://github.com/rahil-test123/airsentinel','tests':counts,
        'presentation':'https://chatgpt.com/space/page_bc8aced5b7908191aaef1298ca0c35f2',
        'perimetre':'Pékin historique; cinq capteurs simulés; modèles horaires et journaliers distincts',
        'limites_externes':['Clé OpenAQ personnelle absente; collecte authentifiée à valider',
            'Acceptation pédagogique des données UCI et capteurs simulés à confirmer'],
        'fichiers_proteges_initialement':len(protected),
        'sha256':{p.relative_to(ROOT).as_posix():digest(p) for p in files if p.name!='MANIFESTE_AIRSENTINEL.json'}}
    (ROOT/'MANIFESTE_AIRSENTINEL.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    output=ROOT/'livrables/AirSentinel_projet_complet.zip'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in payload():z.write(p,'AirSentinel/'+p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        for file,expected in manifest['sha256'].items():assert hashlib.sha256(z.read('AirSentinel/'+file)).hexdigest()==expected,file
        assert not any(n.endswith('/.env') or '/runtime/' in n or '/.venv/' in n for n in z.namelist())
    print(json.dumps({'archive':str(output),'Mo':round(output.stat().st_size/1e6,2),'fichiers':len(manifest['sha256']),'tests':counts},ensure_ascii=False))


if __name__=='__main__':main()
