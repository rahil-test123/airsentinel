"""Exports UTC de la fiche; les fichiers historiques ne sont pas réécrits."""
import pandas as pd


def utc(series):
    dates = pd.to_datetime(series)
    if dates.dt.tz is None:
        dates = dates.dt.tz_localize('Asia/Shanghai')
    return dates.dt.tz_convert('UTC')


def forecast_fiche(previsions):
    out = previsions.rename(columns={'station':'sensor_id','horizon_h':'horizon',
        'pm25_pred':'prevision','pm25_low':'valeur_basse','pm25_high':'valeur_haute','peak':'pic'}).copy()
    out['timestamp'] = utc(out.emise_a)
    out['cible_utc'] = utc(out.cible)
    return out[['timestamp','sensor_id','horizon','prevision','valeur_basse','valeur_haute','pic','cible_utc']]


def mesures_fiche(ref, lc):
    r = ref.copy()
    r['sensor_id'] = r.station
    r['sensor_type'] = 'reference'
    r['pm25_raw'] = r.get('pm25_raw', r.pm25)
    r['pm25_cal'] = r.pm25
    r['reliability'] = pd.NA  # Aucune fiabilité instrumentale mesurée pour les stations UCI.
    r['provenance'] = 'UCI Beijing; observation historique nettoyée'
    l = lc.copy()
    l['sensor_type'] = 'low_cost'
    l['provenance'] = 'Simulation; pas un instrument réel'
    if 'wind_speed' not in l:
        l = l.merge(ref[['station','timestamp','wind_speed']],left_on=['station_ref','timestamp'],right_on=['station','timestamp'],how='left',validate='many_to_one')
    out = pd.concat([r,l],ignore_index=True)
    out['timestamp'] = utc(out.timestamp)
    return out[['timestamp','sensor_id','sensor_type','lat','lon','pm25_raw','pm25_cal',
                'temperature','humidity','wind_speed','reliability','provenance']]
