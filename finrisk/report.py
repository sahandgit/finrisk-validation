"""Produce static, portable validation reports with matched figures and tables."""
from pathlib import Path
import html
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

def make_report(path, summary, forecasts):
    path=Path(path)
    credit=summary["credit"]; market=summary["market"]
    plt.style.use("seaborn-v0_8-whitegrid")
    fig,ax=plt.subplots(figsize=(8,5))
    d=pd.DataFrame(credit["reliability"])
    for (model,mode),group in d.groupby(["model","mode"]):
        ax.plot(group.predicted,group.observed,"o-",label=f"{model} / {mode}",alpha=.8)
    ax.plot([0,1],[0,1],"k--",label="ideal");ax.set(xlabel="Predicted PD",ylabel="Observed rate",
        title="Held-out credit calibration",xlim=(0,1),ylim=(0,1));ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(path/"calibration.png",dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5))
    for name,g in forecasts.groupby("model"):
        ax.plot(pd.to_datetime(g.date),g["var"],label=f"{name} VaR",linewidth=1.1)
    g=forecasts[forecasts.model=="garch_normal"]
    ax.plot(pd.to_datetime(g.date),g.actual,color="gray",alpha=.45,label="Observed loss",linewidth=.75)
    ax.scatter(pd.to_datetime(g[g.exception==1].date),g[g.exception==1].actual,
               color="firebrick",s=12,label="GARCH exceptions")
    ax.set(ylabel="CAD loss",title=f"Rolling chronological {market['confidence']:.0%} risk backtest");ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(path/"market.png",dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for i,r in enumerate(credit["envelopes"]):
        for j,label in enumerate(("adjusted","stress")):
            xpos=2*i+j
            med=r[f"{label}_median"]
            ax.errorbar(xpos,med,yerr=[[med-r[f"{label}_low"]],[r[f"{label}_high"]-med]],
                       fmt="o",capsize=5)
    labels=[f"{r['model']}\n{label}" for r in credit["envelopes"] for label in ("baseline adjusted","stress")]
    ax.set_xticks(range(len(labels)),labels,fontsize=8);ax.set(ylabel="Illustrative loss, source units",
              title="Calibration-residual bootstrap stress envelope (95% percentile range)")
    fig.tight_layout();fig.savefig(path/"stress.png",dpi=140);plt.close(fig)
    def table(rows): return pd.DataFrame(rows).to_html(index=False,float_format=lambda v:f"{v:,.4f}",border=0,escape=True)
    title="FinRisk | Validation Report"
    body=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{title}</title><style>body{{font-family:system-ui;max-width:1180px;margin:45px auto;padding:20px;color:#182339}}
h1,h2{{color:#0d4d60}}table{{border-collapse:collapse;font-size:.83rem;display:block;overflow-x:auto}}
td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:right}}th{{background:#e6f3f4}}img{{max-width:100%}}
aside{{background:#edf3fa;padding:15px}}section{{margin:28px 0}}</style>
<h1>{title}</h1><aside>Data: <b>{html.escape(summary['data_kind'])}</b> | Run {html.escape(summary['run_id'])}. Educational demonstration, not a bank-approved or regulatory model.</aside>
<section><h2>Credit discrimination and reliability</h2><p>Distinct training, calibration, reference and final test groups; UCI is cross-sectional, not an out-of-time test.</p>
{table(credit['metrics'])}<img src="calibration.png" alt="Credit reliability curves"><h3>Subgroup monitoring (audit only)</h3>{table(credit['subgroup_audit'])}</section>
<section><h2>Calibration-aware credit stress</h2><p>Illustrative ECL, {html.escape(credit['currency'])}. Only bin-residual sampling uncertainty is represented; EAD and LGD are assumed.</p>
<img src="stress.png" alt="Credit stress envelope">{table(credit['envelopes'])}</section>
<section><h2>Market model validation</h2><p>Rolling window of {market['window']} trading days; {market['garch_fallbacks']} of {market['garch_fits']} GARCH fits used a documented fallback.</p>
{table(market['metrics'])}<img src="market.png" alt="Chronological VaR and exceptions"><h3>FX stress</h3>{table(market['stress'])}</section>
<p>All metrics generated from the run; no business efficacy or regulatory approval is implied.</p></html>"""
    (path/"index.html").write_text(body)
