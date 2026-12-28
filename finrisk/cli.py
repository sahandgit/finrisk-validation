"""CLI for deterministic runs and optional publisher-data fetch."""
import argparse
import hashlib
import json
from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/finrisk-mpl")
from .data import fetch_real, real_data, synthetic_data
from .credit import build_credit
from .market import run_market
from .store import save
from .report import make_report
from . import __version__

def main(argv=None):
    parser=argparse.ArgumentParser(prog="finrisk")
    sub=parser.add_subparsers(dest="cmd",required=True)
    fetch=sub.add_parser("fetch");fetch.add_argument("--data-dir",default="data")
    run=sub.add_parser("run");run.add_argument("--data",choices=["synthetic","real"],default="synthetic")
    run.add_argument("--data-dir",default="data");run.add_argument("--out",default="outputs")
    run.add_argument("--seed",type=int,default=42);run.add_argument("--draws",type=int,default=300)
    run.add_argument("--confidence",type=float,default=.99);run.add_argument("--window",type=int,default=250)
    serve=sub.add_parser("serve");serve.add_argument("--db",default="outputs/risk.db");serve.add_argument("--port",type=int,default=8000)
    args=parser.parse_args(argv)
    if args.cmd=="fetch":
        print(json.dumps(fetch_real(args.data_dir),indent=2));return
    if args.cmd=="serve":
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(args.db),host="127.0.0.1",port=args.port);return
    credit,fx,provenance=real_data(args.data_dir) if args.data=="real" else synthetic_data(seed=args.seed)
    params={"data_kind":args.data,"provenance":provenance,"seed":args.seed,"draws":args.draws,
            "confidence":args.confidence,"window":args.window,"version":__version__}
    run_id=hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()[:12]
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    c=build_credit(credit,seed=args.seed,draws=args.draws)
    f,m=run_market(fx,seed=args.seed,confidence=args.confidence,window=args.window)
    summary=dict(**params,run_id=run_id,credit=c,market=m)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    f.to_csv(out/"market_forecasts.csv",index=False)
    save(out/"risk.db",run_id,args.data,summary,f)
    make_report(out,summary,f)
    print(json.dumps({"run_id":run_id,"report":str(out/"index.html"),"data":args.data},indent=2))
if __name__=="__main__": main()
