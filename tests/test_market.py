import numpy as np
import pytest
from finrisk.data import synthetic_data
from finrisk.market import empirical_tail, garch_fit, backtest_stats,run_market

def test_known_fractional_es():
    var,es=empirical_tail([1,2,3,4],.625)
    assert var==3
    assert es==pytest.approx((4+3*.5)/1.5)
    assert es>=var

def test_boundary_backtest():
    stats=backtest_stats([0]*100,.99)
    assert stats["exceptions"]==0 and stats["independence_p"] is None
    assert np.isfinite(stats["kupiec_p"])
    assert backtest_stats([1]*100,.99)["exceptions"]==100

def test_stationary_garch():
    r=np.random.default_rng(2).normal(0,.01,250)
    w,a,b,ok=garch_fit(r)
    assert w>0 and a>=0 and b>=0 and a+b<1

def test_no_future_leakage_and_loss_orientation():
    _,fx,_=synthetic_data(days=98)
    a,m=run_market(fx,window=40,mc_draws=500)
    changed=fx.copy();changed.iloc[-1]*=2
    b,_=run_market(changed,window=40,mc_draws=500)
    np.testing.assert_allclose(a[["var","es"]],b[["var","es"]])
    assert (a.es>=a["var"]-1e-9).all()
    assert a.iloc[-1].actual!=b.iloc[-1].actual
    assert m["stress"][0]["loss"]==100000
