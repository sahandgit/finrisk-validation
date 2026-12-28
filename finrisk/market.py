"""One-day linear USD FX exposure, rolling loss forecasts and validation."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import xlogy
from scipy.stats import chi2, norm

def empirical_tail(losses, confidence):
    losses=np.asarray(losses,float)
    if len(losses)<2 or not np.isfinite(losses).all() or not 0<confidence<1:
        raise ValueError("Invalid loss sample or confidence")
    # Exact fractional empirical tail mass; includes partial weight at boundary.
    ordered=np.sort(losses)[::-1]
    mass=(1-confidence)*len(ordered)
    k=int(np.floor(mass)); f=mass-k
    es=(ordered[:k].sum() + (ordered[k]*f if k<len(ordered) else 0))/mass
    var=np.quantile(losses,confidence,method="inverted_cdf")
    return float(var),float(es)

def _garch_variance(r, w,a,b):
    h=max(float(np.var(r)),1e-8)
    for x in r:
        h=w+a*x*x+b*h
    return h

def garch_fit(r):
    """Zero-mean Gaussian QMLE on scaled returns; stationarity constraint."""
    r=np.asarray(r,float)*100
    initial=max(np.var(r),1e-8)
    def nll(p):
        w,a,b=p
        h=initial; score=0.
        for x in r:
            score+=np.log(h)+x*x/h
            h=w+a*x*x+b*h
        return score/2
    bounds=[(1e-8,max(initial*10,1e-6)),(1e-6,.999),(1e-6,.999)]
    fit=minimize(nll,[max(.05*initial,1e-7),.08,.87],method="SLSQP",
                 bounds=bounds,constraints=[{"type":"ineq","fun":lambda p:.999-p[1]-p[2]}],
                 options={"maxiter":100,"ftol":1e-7})
    p=fit.x
    accepted=bool(fit.success and np.isfinite(p).all() and p[1]+p[2]<1 and p[0]>0)
    # Document actual fallback counts, not silent use.
    if not accepted:
        p=np.array([.05*initial,.08,.87])
    return p[0]/10000,p[1],p[2],accepted

def backtest_stats(exceptions, confidence):
    x=np.asarray(exceptions,int); n=len(x); p=1-confidence; k=int(x.sum())
    if n<2 or not set(np.unique(x)).issubset({0,1}) or not 0<p<1:
        raise ValueError("Invalid exception sequence")
    def ll(k,n,p): return xlogy(k,p)+xlogy(n-k,1-p)
    uc=max(0.,float(2*(ll(k,n,k/n)-ll(k,n,p))))
    n00=int(np.sum((x[:-1]==0)&(x[1:]==0))); n01=int(np.sum((x[:-1]==0)&(x[1:]==1)))
    n10=int(np.sum((x[:-1]==1)&(x[1:]==0))); n11=int(np.sum((x[:-1]==1)&(x[1:]==1)))
    # Sparse transitions do not support asymptotic conditional-coverage tests.
    independence=None; conditional=None
    if n00+n01 and n10+n11:
        unrestricted=ll(n01,n00+n01,n01/(n00+n01))+ll(n11,n10+n11,n11/(n10+n11))
        restricted=ll(n01+n11,n-1,(n01+n11)/(n-1))
        lr=max(0.,float(2*(unrestricted-restricted)))
        independence=float(chi2.sf(lr,1)); conditional=float(chi2.sf(uc+lr,2))
    return dict(n=n,exceptions=k,expected=n*p,rate=k/n,kupiec_p=float(chi2.sf(uc,1)),
                independence_p=independence,conditional_p=conditional)

def run_market(fx, *, window=250, confidence=.99, notional=1e6, seed=42, mc_draws=10000, refit=20):
    """For each observed return t only use returns up through t-1.
    Fixed CAD notional; exact linear FX return loss, not log P&L.
    """
    if not fx.index.is_unique or not fx.index.is_monotonic_increasing or np.any(fx<=0) or not np.isfinite(fx).all():
        raise ValueError("FX must be sorted unique, positive and finite")
    r=fx.pct_change().dropna()
    if window<30 or len(r)<=window+2 or notional<=0 or refit<1 or mc_draws<100 or not 0<confidence<1:
        raise ValueError("Insufficient market history or bad configuration")
    rows=[]; fallback=0; fits=0; rng=np.random.default_rng(seed)
    # Common standard normal draws reduce forecast-to-forecast simulation noise.
    z=rng.standard_normal(mc_draws)
    for t in range(window,len(r)):
        hist=r.iloc[t-window:t].to_numpy()
        if (t-window)%refit==0:
            w,a,b,accepted=garch_fit(hist)
            fits+=1; fallback+=int(not accepted)
        variance=_garch_variance(hist,w,a,b)
        est={"historical":empirical_tail(-notional*hist,confidence),
             "gaussian_mc":empirical_tail(-notional*(hist.mean()+hist.std(ddof=1)*z),confidence),
             "garch_normal":(-notional*np.sqrt(variance)*norm.ppf(1-confidence),
                             notional*np.sqrt(variance)*norm.pdf(norm.ppf(confidence))/(1-confidence))}
        realized=-notional*float(r.iloc[t])
        for name,(var,es) in est.items():
            rows.append(dict(date=r.index[t].date().isoformat(), model=name, actual=realized, var=var,
                             es=es, exception=int(realized>var)))
    df=pd.DataFrame(rows)
    metrics=[]
    for name,g in df.groupby("model"):
        stat=backtest_stats(g["exception"],confidence)
        d=g["actual"]-g["var"]
        # Quantile pinball loss: proper score for VaR, lower better.
        pinball=np.mean(np.maximum(confidence*d,(confidence-1)*d))
        tail=g[g["exception"]==1]
        metrics.append(dict(model=name,**stat,pinball=float(pinball),
                            mean_es=float(g.es.mean()),actual_tail_mean=float(tail.actual.mean()) if len(tail) else None,
                            es_on_exceptions=float(tail.es.mean()) if len(tail) else None))
    current=fx.iloc[-1]
    stress=[dict(scenario=f"FX return {s:+.0%}",return_shock=s,loss=-notional*s,
                 stressed_rate=float(current*(1+s))) for s in [-.10,-.05,-.025,.025,.05,.10]]
    return df,dict(metrics=metrics,stress=stress,confidence=confidence,window=window,
                   notional_cad=notional,garch_fits=fits,garch_fallbacks=fallback,refit=refit,mc_draws=mc_draws)
