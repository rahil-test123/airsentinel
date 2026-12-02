"""Télécharge les fichiers bruts officiels, sans écraser des fichiers existants différents."""
import hashlib
from io import BytesIO
from pathlib import Path
import zipfile
import requests


def fichiers_csv(blob,profondeur=0):
    if profondeur>3:raise ValueError('Archives imbriquées trop profondément')
    result={}
    with zipfile.ZipFile(BytesIO(blob)) as z:
        for name in z.namelist():
            if name.lower().endswith('.zip'):
                result.update(fichiers_csv(z.read(name),profondeur+1))
            elif name.endswith('.csv') and Path(name).name.startswith('PRSA_Data_'):
                key=Path(name).name
                if key in result:raise ValueError('Station dupliquée dans l’archive')
                result[key]=z.read(name)
    return result


if __name__=='__main__':
    url='https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip'
    r=requests.get(url,timeout=(15,180));r.raise_for_status()
    root=Path('PRSA_Data_20130301-20170228');root.mkdir(exist_ok=True)
    members=fichiers_csv(r.content)
    assert len(members)==12,('Nombre inattendu de stations',len(members))
    for name,data in members.items():
        target=root/name
        if target.exists() and hashlib.sha256(target.read_bytes()).digest()!=hashlib.sha256(data).digest():
            raise RuntimeError(f'Fichier existant différent : {target}')
        target.write_bytes(data)
    print('Douze CSV UCI disponibles dans',root)
