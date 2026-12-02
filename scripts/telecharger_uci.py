"""Télécharge les fichiers bruts officiels, sans écraser des fichiers existants différents."""
import hashlib
from io import BytesIO
from pathlib import Path
import zipfile
import requests


if __name__=='__main__':
    url='https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip'
    r=requests.get(url,timeout=(15,180));r.raise_for_status()
    root=Path('PRSA_Data_20130301-20170228');root.mkdir(exist_ok=True)
    with zipfile.ZipFile(BytesIO(r.content)) as z:
        members=[n for n in z.namelist() if n.endswith('.csv') and Path(n).name.startswith('PRSA_Data_')]
        assert len(members)==12,('Nombre inattendu de stations',len(members))
        for name in members:
            data=z.read(name)
            target=root/Path(name).name
            if target.exists() and hashlib.sha256(target.read_bytes()).digest()!=hashlib.sha256(data).digest():
                raise RuntimeError(f'Fichier existant différent : {target}')
            target.write_bytes(data)
    print('Douze CSV UCI disponibles dans',root)
