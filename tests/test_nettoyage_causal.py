"""Tests de causalité, provenance et conservation de la météo signée."""
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
import nettoyage_donnees as clean


def frame(values, col='pm25'):
    rows=[]
    for s,seq in values.items():
        for t,v in zip(pd.date_range('2014-01-01',periods=len(seq),freq='h'),seq):
            rows.append({'station':s,'timestamp':t,col:v})
    return pd.DataFrame(rows)


def realistic(n=200):
    rng=np.random.default_rng(42);rows=[]
    for i,s in enumerate(clean.STATIONS):
        for j,t in enumerate(pd.date_range('2014-01-01',periods=n,freq='h')):
            p=30+5*np.sin(j/12)+i+rng.normal()
            rows.append({'station':s,'timestamp':t,'pm25':p,'pm10':p+30,
                'so2':8+i*.1,'no2':20+i,'co':500+i,'o3':40+i,
                'temperature':-8+j*.05+i*.1,'dewpoint':-14+j*.03,
                'pressure':1020-j*.01,'rain':0.,'wind_speed':5+i*.1,'wind_dir':'N'})
    d=pd.DataFrame(rows)
    for c in clean.POLLUANTS+clean.METEO:
        d.loc[(d.index%67==0)&d.timestamp.gt(d.timestamp.min()),c]=np.nan
    d.loc[(d.index%79==0)&d.timestamp.gt(d.timestamp.min()),'wind_dir']=np.nan
    return d


def pipeline(d):
    return clean.enrichir(clean.completer(clean.retirer_aberrants(d.copy())))


def test_spatial_before_previous_value_and_flags():
    d=frame({'A':[10.,20.,np.nan,np.nan,12.],
             'B':[30.,40.,50.,np.nan,32.],
             'C':[50.,60.,70.,np.nan,52.]})
    result=clean.completer_serie(d,'pm25',flag=True)
    a=result[result.station.eq('A')].reset_index(drop=True)
    assert a.loc[2,'pm25']==60 and a.loc[2,'pm25_flag']==1
    assert a.loc[3,'pm25']==60 and a.loc[3,'pm25_flag']==2
    assert a.loc[4,'pm25']==12 and a.loc[4,'pm25_flag']==0


@pytest.mark.parametrize('col',['temperature','dewpoint'])
def test_negative_meteorology_is_preserved(col):
    d=frame({'A':[-10.,np.nan,-12.],'B':[-8.,-6.,-4.],'C':[-12.,-10.,-8.]},col)
    out=clean.completer_serie(d,col)
    a=out[out.station.eq('A')][col].to_list()
    assert a==[-10.,-8.,-12.]


def test_zero_city_median_is_finite():
    d=frame({'A':[0.,np.nan]*50,'B':[0.]*100,'C':[0.]*100})
    out=clean.completer_serie(d,'pm25',flag=True)
    assert np.isfinite(out.pm25).all() and out.pm25.eq(0).all()


def test_unobserved_initial_hour_is_not_invented():
    d=frame({'A':[np.nan,20.],'B':[np.nan,30.]})
    out=clean.completer_serie(d,'pm25',flag=True)
    first=out[out.timestamp.eq(out.timestamp.min())]
    assert first.pm25.isna().all() and first.pm25_flag.isna().all()


def test_blocked_sensor_is_removed_only_after_elapsed_twelve_hours():
    d=realistic(20)
    mask=d.station.eq('Aotizhongxin')
    d.loc[mask,'pm25']=20.
    out=clean.retirer_aberrants(d)
    seq=out.loc[mask,'pm25']
    assert seq.iloc[:11].notna().all()
    assert seq.iloc[11:].isna().all()


def test_past_prefix_equals_full_dataset():
    d=realistic();cut=pd.Timestamp('2014-01-04 12:00')
    full=pipeline(d)
    prefix=pipeline(d.loc[d.timestamp.le(cut)])
    assert_frame_equal(full.loc[full.timestamp.le(cut)].reset_index(drop=True),prefix.reset_index(drop=True))


def test_modifying_future_cannot_change_past():
    d=realistic();cut=pd.Timestamp('2014-01-04 12:00')
    full=pipeline(d)
    future=d.copy();mask=future.timestamp.gt(cut)
    future.loc[mask,clean.POLLUANTS+clean.METEO]=10000.
    future.loc[mask,'wind_dir']='S'
    altered=pipeline(future)
    assert_frame_equal(full.loc[full.timestamp.le(cut)].reset_index(drop=True),
                       altered.loc[altered.timestamp.le(cut)].reset_index(drop=True))


def test_short_gap_never_uses_following_observation():
    d=frame({'A':[10.,np.nan,100.], 'B':[np.nan,np.nan,np.nan]})
    out=clean.completer_serie(d,'pm25',flag=True)
    a=out[out.station.eq('A')].reset_index(drop=True)
    assert a.loc[1,'pm25']==10 and a.loc[1,'pm25_flag']==2


def test_invalid_spatial_estimate_falls_back_without_global_upper_clip():
    values={'A':[9000.]*60,'B':[3000.]*60,'C':[3000.]*60}
    values['A'][55]=np.nan;values['B'][55]=values['C'][55]=5000.
    d=frame(values,'co')
    out=clean.completer_serie(d,'co')
    assert out.loc[out.station.eq('A'),'co'].iloc[55]==9000.
