"""Variables causales communes à l'apprentissage et à l'inférence (Pékin UTC+8)."""
import numpy as np
import pandas as pd

HORIZONS = (24, 48)
METEO = ['temperature', 'humidity', 'dewpoint', 'pressure', 'rain', 'wind_speed']
FORBIDDEN = {'pm25_raw', 'pm25_flag', 'pm25_24h_mean', 'peak', 'split'}
WIND = ['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW']


def ordered(frame):
    d = frame.copy()
    d['timestamp'] = pd.to_datetime(d.timestamp)
    if d.timestamp.dt.tz is not None:
        d['timestamp'] = d.timestamp.dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
    if d.duplicated(['station', 'timestamp']).any():
        raise ValueError('Doublon station/heure')
    d = d.sort_values(['station','timestamp']).reset_index(drop=True)
    delta = d.groupby('station').timestamp.diff().dropna()
    if not delta.eq(pd.Timedelta(hours=1)).all():
        raise ValueError('Historique non horaire : décalage par ligne interdit')
    return d


def build_features(frame, stations):
    d = ordered(frame)
    if set(d.station) - set(stations):
        raise ValueError('Station inconnue du modèle')
    x = d[METEO + ['lat', 'lon']].astype(float).copy()
    x['pm25_now'] = d.pm25.astype(float)
    g = d.groupby('station', sort=False).pm25
    for lag in (1,24,48):
        x[f'pm25_lag_{lag}'] = g.shift(lag)
    x['pm25_roll24_mean'] = g.transform(lambda s:s.rolling(24,min_periods=24).mean())
    x['pm25_roll24_std'] = g.transform(lambda s:s.rolling(24,min_periods=24).std())
    for name, value, period in [('hour',d.timestamp.dt.hour,24),
                                ('dayofweek',d.timestamp.dt.day_of_week,7),
                                ('month',d.timestamp.dt.month-1,12)]:
        x[name] = value if name != 'month' else value+1
        x[name+'_sin'] = np.sin(2*np.pi*value/period)
        x[name+'_cos'] = np.cos(2*np.pi*value/period)
    angle = d.wind_dir.map({s:i*2*np.pi/16 for i,s in enumerate(WIND)})
    if angle.isna().any():
        raise ValueError('Direction de vent inconnue')
    x['wind_sin'],x['wind_cos'] = np.sin(angle),np.cos(angle)
    x['zone_urbaine'] = d.zone.eq('urbaine').astype(float)
    for s in stations:
        x['station_'+s] = d.station.eq(s).astype(float)
    if FORBIDDEN & set(x):
        raise AssertionError('Variable interdite')
    return d,x.astype('float32')


def supervised(frame, stations):
    d,x = build_features(frame, stations)
    g = d.groupby('station', sort=False)
    for h in HORIZONS:
        d[f'y_{h}'] = g.pm25.shift(-h)
        d[f'target_time_{h}'] = g.timestamp.shift(-h)
        d[f'target_split_{h}'] = g.split.shift(-h)
        d[f'target_flag_{h}'] = g.pm25_flag.shift(-h)
        # Définition journalière : moyenne réelle des 24 h précédant la cible.
        d[f'daily_mean_{h}'] = g.pm25_24h_mean.shift(-h)
    d['history_measured'] = g.pm25_flag.transform(
        lambda s:s.eq(0).rolling(49,min_periods=49).sum().eq(49))
    d['complete'] = x.notna().all(axis=1) & d.y_48.notna() & d.y_24.notna()
    return d,x


def partitions(d):
    """Purge de 48 h à chaque frontière; mêmes origines pour tous les modèles."""
    future = d.target_time_48
    valid = d.complete
    train = valid & d.split.eq('train') & future.lt(pd.Timestamp('2015-12-01'))
    select = valid & d.timestamp.ge(pd.Timestamp('2015-12-01')) & future.lt(pd.Timestamp('2016-02-01')) & d.split.eq('train')
    calibrate = valid & d.timestamp.ge(pd.Timestamp('2016-02-01')) & future.lt(pd.Timestamp('2016-03-01')) & d.split.eq('train')
    test = valid & d.split.eq('test') & d.target_split_24.eq('test') & d.target_split_48.eq('test')
    return {'fit':train,'selection':select,'calibration':calibrate,'test':test}


def latest(frame, hour, stations, feature_names):
    hour = pd.Timestamp(hour)
    if hour.tzinfo is not None:
        hour = hour.tz_convert('Asia/Shanghai').tz_localize(None)
    frame = frame.copy()
    frame['timestamp'] = pd.to_datetime(frame.timestamp)
    if frame.timestamp.dt.tz is not None:
        frame['timestamp'] = frame.timestamp.dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
    # Défense explicite : même si l'appelant donne le futur, il est ignoré.
    frame = frame.loc[frame.timestamp.between(hour-pd.Timedelta(hours=71),hour)]
    d,x = build_features(frame,stations)
    mask = d.timestamp.eq(hour)
    meta,features = d.loc[mask],x.loc[mask,feature_names]
    if set(meta.station) != set(stations) or len(meta) != 12:
        raise ValueError('Les 12 stations sont requises à l’heure du cycle')
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError('Au moins 49 heures complètes par station sont nécessaires')
    return meta,features
