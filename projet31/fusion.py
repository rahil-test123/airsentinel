"""Transfert expérimental de capteurs vers leur station voisine; repli explicite."""
import numpy as np
import pandas as pd
from agents.previsionniste import AgentPrevisionniste


def fusionner(reference, capteurs, mode='calibre', exclus=()):
    if mode not in {'reference','brut','calibre'}:
        raise ValueError('Source de prévision inconnue')
    ref = reference.copy()
    if mode=='reference':
        return ref, {'source':'reference','valeurs_capteurs':0,'replis_reference':0}
    col = 'pm25_raw' if mode=='brut' else 'pm25_cal'
    c = capteurs.loc[~capteurs.sensor_id.isin(exclus)].copy()
    c = c.loc[c[col].notna() & np.isfinite(c[col]) & c[col].ge(0)]
    # Aucun capteur futur n'est introduit dans une fenêtre tronquée de référence.
    c = c.loc[c.timestamp.le(ref.timestamp.max())]
    series = c.groupby(['station_ref','timestamp'])[col].median()
    values = series.reindex(pd.MultiIndex.from_frame(ref[['station','timestamp']]))
    eligible = ref.station.isin(capteurs.station_ref.unique())
    present = eligible & values.notna().to_numpy()
    ref.loc[present,'pm25'] = values.to_numpy()[present]
    return ref, {'source':mode,'valeurs_capteurs':int(present.sum()),
        'replis_reference':int((eligible & ~present).sum()),
        'limite':'Transfert expérimental à la station voisine; modèle entraîné sur référence.'}


class PrevisionnisteFusion(AgentPrevisionniste):
    def __init__(self, mode='calibre'):
        super().__init__()
        self.mode = mode

    def run(self, etat):
        ref, provenance = fusionner(etat['fenetre_ref'],etat['lc_calibre'],self.mode,etat.get('capteurs_exclus',[]))
        work = dict(etat, fenetre_ref=ref)
        super().run(work)
        etat['previsions'] = work['previsions']
        etat['provenance_prevision'] = provenance
        etat['journal'].append({'heure':str(etat['heure']),'agent':'Prévisionniste','decision':'source des variables',
            'raison':f"Source {self.mode}; {provenance['valeurs_capteurs']} valeurs capteurs, {provenance['replis_reference']} replis référence dans l’historique. Transfert expérimental."})
        return etat
