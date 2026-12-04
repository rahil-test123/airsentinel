"""Mémoire SQLite transactionnelle, sérialisation JSON des états et des journaux."""
from io import StringIO
import json
from pathlib import Path
import sqlite3
import uuid
import numpy as np
import pandas as pd


def encode(value):
    if isinstance(value, pd.DataFrame):
        return {'__frame__': value.to_json(orient='table', date_format='iso', index=False),
                'dtypes':{str(c):str(t) for c,t in value.dtypes.items()}}
    if isinstance(value, (pd.Timestamp,)):
        return {'__timestamp__': value.isoformat()}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def decode(value):
    if '__frame__' in value:
        frame=pd.read_json(StringIO(value['__frame__']), orient='table')
        return frame.astype(value.get('dtypes',{}))
    if '__timestamp__' in value:
        return pd.Timestamp(value['__timestamp__'])
    return value


class Memoire:
    def __init__(self, chemin='runtime/memoire.sqlite3', espace='demo'):
        self.chemin = str(chemin)
        self.espace = espace
        Path(chemin).parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript('''
              CREATE TABLE IF NOT EXISTS cycles (
                id TEXT PRIMARY KEY, espace TEXT NOT NULL, heure TEXT NOT NULL,
                statut TEXT NOT NULL, etat TEXT NOT NULL, cree TEXT DEFAULT CURRENT_TIMESTAMP);
              CREATE TABLE IF NOT EXISTS decisions (
                cycle_id TEXT NOT NULL, ordre INTEGER NOT NULL, agent TEXT,
                decision TEXT, contenu TEXT NOT NULL, PRIMARY KEY(cycle_id, ordre));
              CREATE TABLE IF NOT EXISTS memoire_agents (
                espace TEXT PRIMARY KEY, contenu TEXT NOT NULL);
              CREATE INDEX IF NOT EXISTS cycles_espace ON cycles(espace, cree);
            ''')

    def connection(self):
        db = sqlite3.connect(self.chemin, timeout=30)
        db.execute('PRAGMA journal_mode=WAL')
        return db

    def sauver(self, etat, agents):
        ident = etat.setdefault('cycle_id', str(uuid.uuid4()))
        body = json.dumps(etat, default=encode, ensure_ascii=False, allow_nan=False)
        memory = json.dumps(agents, default=encode, ensure_ascii=False, allow_nan=False)
        with self.connection() as db:
            db.execute('INSERT INTO cycles(id,espace,heure,statut,etat) VALUES(?,?,?,?,?) '
                       'ON CONFLICT(id) DO UPDATE SET statut=excluded.statut,etat=excluded.etat',
                       (ident, self.espace, str(etat['heure']), etat['statut'], body))
            db.execute('DELETE FROM decisions WHERE cycle_id=?', (ident,))
            db.executemany('INSERT INTO decisions VALUES(?,?,?,?,?)',
                [(ident, i, j.get('agent'), j.get('decision'), json.dumps(j, ensure_ascii=False, default=encode))
                 for i,j in enumerate(etat.get('journal', []))])
            db.execute('INSERT INTO memoire_agents VALUES(?,?) '
                       'ON CONFLICT(espace) DO UPDATE SET contenu=excluded.contenu', (self.espace, memory))
        return ident

    def restaurer_agents(self):
        with self.connection() as db:
            row = db.execute('SELECT contenu FROM memoire_agents WHERE espace=?', (self.espace,)).fetchone()
        return json.loads(row[0], object_hook=decode) if row else None

    def charger_cycle(self, ident):
        with self.connection() as db:
            row = db.execute('SELECT etat FROM cycles WHERE id=? AND espace=?', (ident,self.espace)).fetchone()
        if not row:
            raise KeyError('Cycle introuvable dans cet espace')
        return json.loads(row[0], object_hook=decode)

    def dernier_cycle(self):
        with self.connection() as db:
            row = db.execute('SELECT id FROM cycles WHERE espace=? ORDER BY rowid DESC LIMIT 1', (self.espace,)).fetchone()
        return self.charger_cycle(row[0]) if row else None

    def reserver(self, ident):
        """Réserve atomiquement un cycle en attente : un seul opérateur peut le traiter."""
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            n = db.execute("UPDATE cycles SET statut='décision en cours' WHERE id=? AND espace=? AND statut='conseil en attente'",
                           (ident, self.espace)).rowcount
        if n != 1:
            raise ValueError('Ce cycle ne demande plus de validation')

    def liberer(self, ident):
        """Annule une réservation si la reprise a échoué : le cycle redevient en attente."""
        with self.connection() as db:
            db.execute("UPDATE cycles SET statut='conseil en attente' WHERE id=? AND espace=? AND statut='décision en cours'",
                       (ident, self.espace))

    def decider(self,ident,approuve):
        """Décision atomique : deux opérateurs ne peuvent traiter deux fois le brouillon."""
        if type(approuve) is not bool:
            raise TypeError('Décision booléenne explicite requise')
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT etat FROM cycles WHERE id=? AND espace=?',(ident,self.espace)).fetchone()
            if not row:raise KeyError('Cycle introuvable dans cet espace')
            etat=json.loads(row[0],object_hook=decode)
            if etat['statut']!='conseil en attente':raise ValueError('Ce cycle ne demande plus de validation')
            if not etat.get('critique',{}).get('valide'):raise ValueError('Conseil non validé par le Critique')
            etat['validation']={'statut':'validé' if approuve else 'refusé','requise':True}
            etat['conseil_publie']=etat['conseil'] if approuve else None
            etat['statut']='publié' if approuve else 'conseil refusé'
            j={'heure':str(etat['heure']),'agent':'Opérateur','decision':'validation humaine' if approuve else 'refus humain',
               'raison':'Décision explicite après reprise depuis SQLite'}
            etat['journal'].append(j)
            db.execute('UPDATE cycles SET statut=?,etat=? WHERE id=? AND espace=?',
                (etat['statut'],json.dumps(etat,default=encode,ensure_ascii=False,allow_nan=False),ident,self.espace))
            db.execute('INSERT INTO decisions VALUES(?,?,?,?,?)',(ident,len(etat['journal'])-1,j['agent'],j['decision'],json.dumps(j,ensure_ascii=False)))
        return etat
