import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from pvlib import temperature


@pytest.mark.parametrize('tz', [None, 'UTC', 'Etc/GMT+5'])
def test_fuentes_tz_aware_index(tz):
    index = pd.date_range('2019-01-01', freq='h', periods=3, tz=tz)
    poa_global = pd.Series(1000, index=index)
    temp_air = pd.Series(20, index=index)
    wind_speed = pd.Series(1, index=index)

    result = temperature.fuentes(
        poa_global=poa_global,
        temp_air=temp_air,
        wind_speed=wind_speed,
        noct_installed=45,
    )

    expected = pd.Series([47.85, 50.85, 50.85], index=index, name='tmod')
    assert_series_equal(result, expected)


def test_fuentes_tz_aware_matches_tz_naive():
    index_naive = pd.date_range('2019-01-01', freq='h', periods=3)
    index_aware = index_naive.tz_localize('UTC')

    kwargs_naive = {
        'poa_global': pd.Series(1000, index_naive),
        'temp_air': pd.Series(20, index_naive),
        'wind_speed': pd.Series(1, index_naive),
        'noct_installed': 45,
    }
    kwargs_aware = {
        'poa_global': pd.Series(1000, index_aware),
        'temp_air': pd.Series(20, index_aware),
        'wind_speed': pd.Series(1, index_aware),
        'noct_installed': 45,
    }

    result_naive = temperature.fuentes(**kwargs_naive)
    result_aware = temperature.fuentes(**kwargs_aware)

    assert_series_equal(
        result_aware,
        pd.Series(result_naive.values, index=index_aware, name='tmod'),
    )