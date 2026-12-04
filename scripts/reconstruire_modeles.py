"""Reconstruit tous les modèles sur la machine locale, à partir des données du dépôt.

À utiliser si un fichier de models/ est abîmé ou si l'on veut vérifier que les résultats
se reproduisent. Graines fixes : les résultats doivent être identiques ou très proches
(de petites différences numériques restent possibles entre systèmes).

Durée indicative : 40 à 60 minutes (Prophet sur cinq saisons est l'étape la plus longue).

    python scripts/reconstruire_modeles.py            # tout
    python scripts/reconstruire_modeles.py --rapide   # calibrateurs seulement (quelques minutes)
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def lancer(*args):
    print('>>', ' '.join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rapide', action='store_true', help='reconstruire seulement les calibrateurs')
    a = p.parse_args()
    if not (ROOT / 'data/meteo_prevue.parquet').exists():
        lancer('-m', 'forecasting.meteo_prevue')
    lancer('entrainer_calibrateur.py')
    lancer('scripts/completer_experiences.py', '--etape', 'calibration')
    if not a.rapide:
        lancer('entrainer_previsionniste.py')
        lancer('scripts/completer_experiences.py', '--etape', 'journalier')
    print('Modèles reconstruits. Empreintes : models/EMPREINTES.json')


if __name__ == '__main__':
    main()
