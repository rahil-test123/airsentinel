"""Système commun étendu : cinquième capteur, fusion et reprise SQLite."""
from pathlib import Path
import pandas as pd
from agents.collecteur import AgentCollecteur
from superviseur import Superviseur as Base
from .fusion import PrevisionnisteFusion
from .memoire import Memoire


class CollecteurComplet(AgentCollecteur):
    def __post_init__(self):
        super().__post_init__()
        file = Path(self.dossier)/'complet/cinquieme_capteur.csv'
        if file.exists():
            extra = pd.read_csv(file,parse_dates=['timestamp'])
            self.verite_pannes = pd.concat([self.verite_pannes,extra[['timestamp','sensor_id','sim_fault']]],ignore_index=True)
            self.lc = pd.concat([self.lc,extra.drop(columns='sim_fault')],ignore_index=True)


class SystemeComplet(Base):
    def __init__(self, dossier='data', memoire=None, espace='demo', source='reference', critique_llm=False, **kwargs):
        modele = Path('models/calibrateur_complet.joblib')
        if modele.exists():
            kwargs.setdefault('modele_calibrateur',str(modele))
        kwargs.setdefault('previsionniste',PrevisionnisteFusion(source))
        super().__init__(dossier=dossier,**kwargs)
        if critique_llm:
            from .critique import CritiqueLocal
            self.critique = CritiqueLocal()
        self.collecteur = CollecteurComplet(dossier)
        self.memoire = Memoire(memoire,espace) if memoire else None
        if self.memoire:
            saved = self.memoire.restaurer_agents()
            if saved:
                for key in ['corrections','exclus','suspects']:
                    setattr(self.calibrateur,key,saved.get(key,{}))
                if saved.get('derniere_heure'):
                    self._derniere_heure = pd.Timestamp(saved['derniere_heure'])

    def _memoire_agents(self):
        return {**{key:getattr(self.calibrateur,key) for key in ['corrections','exclus','suspects']},
                'derniere_heure':getattr(self,'_derniere_heure',None)}

    def cycle(self,heure,**options):
        out = super().cycle(heure,**options)
        # LangGraph élimine les clés qui ne sont pas déclarées dans son schéma.
        mode = getattr(self.previsionniste,'mode','reference')
        out['source_prevision'] = mode
        if self.memoire:
            self.memoire.sauver(out,self._memoire_agents())
        return out

    def valider_cycle(self,ident,approuve):
        if not self.memoire:
            raise ValueError('Mémoire persistante requise')
        return self.memoire.decider(ident,approuve)
