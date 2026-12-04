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


def sauvegarde_langgraph(chemin):
    """Sauvegarde native LangGraph dans le même fichier SQLite que la mémoire du projet."""
    import sqlite3
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(chemin), check_same_thread=False, timeout=30)
    # Les tableaux pandas de l'état sont sérialisés par pickle (fichier local de confiance).
    return SqliteSaver(conn, serde=JsonPlusSerializer(pickle_fallback=True))


class SystemeComplet(Base):
    def __init__(self, dossier='data', memoire=None, espace='demo', source='reference', critique_llm=False, **kwargs):
        if memoire:
            kwargs.setdefault('checkpointer', sauvegarde_langgraph(memoire))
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
        out = dict(out)
        # LangGraph élimine les clés qui ne sont pas déclarées dans son schéma.
        mode = getattr(self.previsionniste,'mode','reference')
        out['source_prevision'] = mode
        if self.memoire:
            self.memoire.sauver(out,self._memoire_agents())
        return out

    def valider_cycle(self,ident,approuve):
        if not self.memoire:
            raise ValueError('Mémoire persistante requise')
        if type(approuve) is not bool:
            raise TypeError('Décision booléenne explicite requise')
        if self.en_pause(ident):
            # Reprise native du graphe LangGraph ; la réservation empêche une double décision.
            self.memoire.reserver(ident)
            try:
                out = self.reprendre(ident,approuve)
            except Exception:
                self.memoire.liberer(ident)
                raise
            out['source_prevision'] = getattr(self.previsionniste,'mode','reference')
            self.memoire.sauver(out,self._memoire_agents())
            return out
        # Cycles enregistrés avant la sauvegarde native : ancienne reprise par l'état stocké
        return self.memoire.decider(ident,approuve)
