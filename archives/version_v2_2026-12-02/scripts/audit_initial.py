"""Audit avant remplacement des agents; écrit uniquement dans .audit/."""
import hashlib
import json
from pathlib import Path
import sys
import subprocess

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    from pypdf import PdfReader
    from superviseur import Superviseur
    root = Path(__file__).resolve().parents[1]
    overrides = {'agents/previsionniste.py','agents/recommandeur.py','app.py','requirements.txt'}
    source = root/'tmp/archives/systeme/projet31_donnees'
    protected = {p.relative_to(source).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in source.rglob('*') if p.is_file() and p.relative_to(source).as_posix() not in overrides}
    (root/'.audit/protected_hashes.json').write_text(json.dumps(protected,indent=2),encoding='utf-8')
    reader = PdfReader(r'C:\Users\hp\Downloads\rapport_qualite_donnees.pdf')
    text = '\n\n'.join(f'PAGE {i+1}\n{p.extract_text()}' for i,p in enumerate(reader.pages))
    (root/'.audit/rapport_qualite_extrait.txt').write_text(text,encoding='utf-8')
    print('PDF pages',len(reader.pages))
    s = Superviseur(demander_validation=lambda c:None)
    results = []
    for hour,error in [('2016-04-10 12:00',False),('2016-04-10 12:00',True),('2016-12-20 12:00',False)]:
        e = s.cycle(hour,injecter_erreur_conseil=error)
        results.append({'heure':hour,'erreur_injectee':error,'niveau':e['conseil']['niveau'],
            'statut':e['statut'],'critique':e.get('critique'),'journal':e['journal']})
    (root/'.audit/systeme_initial.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    proc = subprocess.run([sys.executable,'verifier_donnees.py'],capture_output=True,text=True,encoding='utf-8')
    (root/'.audit/verification_donnees.txt').write_text(proc.stdout+proc.stderr,encoding='utf-8')
    print(json.dumps([{k:v for k,v in r.items() if k!='journal'} for r in results],ensure_ascii=False))


if __name__=='__main__':
    main()
