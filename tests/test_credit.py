import numpy as np
import pytest
from finrisk.credit import ecl, envelope, partition, build_credit, groups, quantile_bins
from finrisk.data import synthetic_data

def test_ecl_known_and_limits():
    np.testing.assert_allclose(ecl([.1,.2],.5,[100,200]),[5,20])
    assert ecl(1,1,1)==1
    assert ecl(0,1,1)==0
    for args in [(-.1,.5,10),(.5,1.1,10),(.5,.5,-10),(np.nan,.5,10)]:
        with pytest.raises(ValueError): ecl(*args)

def test_partition_disjoint_and_complete():
    df,_,_=synthetic_data(n=1000)
    parts=partition(df)
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)),np.arange(1000))
    assert [len(x) for x in parts]==[600,150,100,150]

def test_constant_bins():
    p=np.full(100,.4); edges=quantile_bins(p)
    assert len(edges)==3
    assert np.all(groups(p,edges)==1)

def test_stress_deterministic_and_adverse():
    rng=np.random.default_rng(1); p=rng.uniform(.1,.6,200);y=rng.binomial(1,p)
    a=envelope(y,p,p,np.full(len(p),100),draws=50)
    b=envelope(y,p,p,np.full(len(p),100),draws=50)
    assert a==b
    assert a["adjusted_low"]<=a["adjusted_median"]<=a["adjusted_high"]
    assert a["stress_median"]>=a["adjusted_median"]
    assert a["stress_point"]>=a["point"]

def test_models_metrics_finite():
    df,_,_=synthetic_data(n=1200)
    out=build_credit(df,draws=30)
    assert len(out["metrics"])==4
    for m in out["metrics"]:
        assert .5<m["auc"]<=1 and 0<=m["brier"]<=1
    assert out["split_counts"]["test"]==180
