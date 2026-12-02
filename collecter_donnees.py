"""Collecte manuelle, sans planification automatique ni écrasement du dataset UCI."""
import argparse
import json
from pathlib import Path
import pandas as pd
from projet31.collecte import OpenAQ,meteo,sauvegarder_mesures,etat_couverture,ErreurCollecte


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stations',action='store_true')
    p.add_argument('--latitude',type=float,default=39.98)
    p.add_argument('--longitude',type=float,default=116.4)
    p.add_argument('--capteur',type=int)
    p.add_argument('--debut');p.add_argument('--fin')
    p.add_argument('--meteo',action='store_true')
    a=p.parse_args()
    out=Path('data/actuelles');out.mkdir(parents=True,exist_ok=True)
    try:
        if a.meteo:
            d=meteo(a.latitude,a.longitude,a.debut,a.fin)
            d.to_csv(out/'meteo.csv',index=False)
            print(f'{len(d)} heures météo enregistrées; source de modèle, pas mesures instrumentales')
        elif a.stations:
            body=OpenAQ().stations(a.latitude,a.longitude)
            (out/'stations_openaq.json').write_text(json.dumps(body,ensure_ascii=False,indent=2),encoding='utf-8')
            print(f"{len(body.get('results',[]))} stations retournées; vérifier dates, instruments et licences")
        elif a.capteur:
            fin=pd.Timestamp(a.fin) if a.fin else pd.Timestamp.now(tz='UTC').floor('h')
            debut=pd.Timestamp(a.debut) if a.debut else fin-pd.Timedelta(hours=72)
            d=OpenAQ().heures(a.capteur,debut,fin)
            sauvegarder_mesures(d)
            d.to_csv(out/f'openaq_{a.capteur}.csv',index=False)
            print(json.dumps(etat_couverture(d),ensure_ascii=False,indent=2))
        else:
            p.print_help()
    except ErreurCollecte as e:
        p.exit(2,str(e)+'\n')


if __name__=='__main__':main()
