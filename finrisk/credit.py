"""Leakage-aware credit models and calibration-uncertainty analysis."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from .data import FEATURES, TARGET

def _logits(p):
    return logit(np.clip(p, 1e-6, 1-1e-6)).reshape(-1, 1)

def ecl(pd_, lgd, ead):
    """Undiscounted, single-horizon illustrative expected loss."""
    p, l, e = np.broadcast_arrays(np.asarray(pd_, float), np.asarray(lgd, float), np.asarray(ead, float))
    if not all(np.isfinite(z).all() for z in (p,l,e)) or np.any((p<0)|(p>1)|(l<0)|(l>1)|(e<0)):
        raise ValueError("PD and LGD must be in [0,1]; EAD non-negative; all finite")
    return p*l*e

def _metrics(y,p):
    return dict(auc=roc_auc_score(y,p), average_precision=average_precision_score(y,p),
                brier=brier_score_loss(y,p), log_loss=log_loss(y,p))

def quantile_bins(p, n=10):
    return np.unique(np.r_[0, np.quantile(p, np.linspace(0,1,n+1)[1:-1]), 1])

def groups(p, edges):
    return np.searchsorted(edges[1:-1], p, side="right")

def reliability(y, p, edges):
    out=[]
    for b in range(len(edges)-1):
        idx = groups(p, edges)==b
        if idx.any():
            out.append(dict(bin=b, count=int(idx.sum()), predicted=float(p[idx].mean()),
                            observed=float(y[idx].mean())))
    return out

def envelope(y_ref, p_ref, p_test, ead, *, seed=42, draws=300, odds=1.75, lgd=.45):
    """Development-only calibration-residual bootstrap with explicit stress.
    Reference split is untouched by model and Platt calibration fitting.
    Each bin resamples independent borrowers; sample mean residual moves test PD
    in that bin. This is not a regulatory confidence interval or tail quantile.
    """
    y_ref=np.asarray(y_ref); p_ref=np.asarray(p_ref); p_test=np.asarray(p_test)
    if draws<20 or odds<=0 or not len(y_ref)==len(p_ref):
        raise ValueError("Invalid bootstrap configuration")
    edges=quantile_bins(p_ref)
    b_ref=groups(p_ref,edges); b_test=groups(p_test,edges)
    rng=np.random.default_rng(seed)
    raw=ecl(p_test, lgd, ead).sum()
    stressed=expit(_logits(p_test).ravel()+np.log(odds))
    point_stress=ecl(stressed, min(1,lgd+.1), ead*1.15).sum()
    base_draws=[]; stress_draws=[]
    pools=[(y_ref-p_ref)[b_ref==k] for k in range(len(edges)-1)]
    for _ in range(draws):
        residuals=np.array([rng.choice(pool,len(pool)).mean() if len(pool) else 0 for pool in pools])
        adjusted=np.clip(p_test+residuals[b_test],1e-6,1-1e-6)
        base_draws.append(ecl(adjusted,lgd,ead).sum())
        stressed_draw=expit(_logits(adjusted).ravel()+np.log(odds))
        stress_draws.append(ecl(stressed_draw,min(1,lgd+.1),ead*1.15).sum())
    lo,med,hi=np.quantile(base_draws,[.025,.5,.975])
    slo,smed,shi=np.quantile(stress_draws,[.025,.5,.975])
    return dict(point=float(raw), adjusted_low=float(lo), adjusted_median=float(med), adjusted_high=float(hi),
                stress_point=float(point_stress), stress_low=float(slo), stress_median=float(smed),
                stress_high=float(shi), lgd=lgd, stress_lgd=min(1,lgd+.1),
                ead_multiplier=1.15, odds_multiplier=odds, draws=draws)

def partition(df, seed=42):
    """60/15/10/15 split, stratified; dataset is a single cross-section."""
    indices=np.arange(len(df)); target=df[TARGET].to_numpy()
    train, rest=train_test_split(indices, test_size=.4, random_state=seed, stratify=target)
    cal, rest=train_test_split(rest, test_size=.625, random_state=seed+1, stratify=target[rest])
    ref, test=train_test_split(rest, test_size=.6, random_state=seed+2, stratify=target[rest])
    return train, cal, ref, test

def build_credit(df, seed=42, draws=300):
    x=df[FEATURES].to_numpy(float); y=df[TARGET].to_numpy(int)
    if not np.isfinite(x).all() or set(np.unique(y))!={0,1}:
        raise ValueError("Credit features must be finite and targets binary")
    train,cal,ref,test=partition(df,seed)
    ead=np.maximum(df["BILL_AMT1"].to_numpy()[test],0)*.75 + .25*df["LIMIT_BAL"].to_numpy()[test]
    models={"logistic":make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=seed)),
            "hist_gradient_boosting":HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,
                                                                  min_samples_leaf=40,random_state=seed)}
    metrics=[]; tables=[]; envelopes=[]; audit=[]
    for name, model in models.items():
        model.fit(x[train],y[train])
        rawcal=model.predict_proba(x[cal])[:,1]
        calibrator=LogisticRegression(C=100,max_iter=1000).fit(_logits(rawcal),y[cal])
        raw=model.predict_proba(x[test])[:,1]
        pred=calibrator.predict_proba(_logits(raw))[:,1]
        pref=calibrator.predict_proba(_logits(model.predict_proba(x[ref])[:,1]))[:,1]
        for mode,v in [("raw",raw),("calibrated",pred)]:
            metrics.append(dict(model=name, mode=mode, **_metrics(y[test],v)))
            for row in reliability(y[test],v,quantile_bins(pref)):
                tables.append(dict(model=name,mode=mode,**row))
        envelopes.append(dict(model=name,**envelope(y[ref],pref,pred,ead,seed=seed,draws=draws)))
        for sex in sorted(df.iloc[test]["SEX"].unique()):
            ix=df.iloc[test]["SEX"].to_numpy()==sex
            audit.append(dict(model=name,group=f"SEX={sex}",n=int(ix.sum()),
                observed=float(y[test][ix].mean()),predicted=float(pred[ix].mean()),
                brier=float(brier_score_loss(y[test][ix],pred[ix]))))
    return dict(metrics=metrics,reliability=tables,envelopes=envelopes,subgroup_audit=audit,
                split_counts=dict(train=len(train),calibration=len(cal),reference=len(ref),test=len(test)),
                defaults=int(y[test].sum()),currency="source units; TWD for UCI / synthetic units for fixture",
                ead_assumption="0.75 * positive latest bill + 0.25 * limit")
