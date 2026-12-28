import json
from pathlib import Path
from fastapi.testclient import TestClient
from finrisk.cli import main
from finrisk.api import create_app
from finrisk.store import read_summary
from finrisk.data import synthetic_data, sha256

def test_cli_and_api(tmp_path):
    out=tmp_path/"out"
    main(["run","--out",str(out),"--draws","30"])
    summary=json.loads((out/"summary.json").read_text())
    assert summary["data_kind"]=="synthetic"
    for file in ["index.html","summary.json","market_forecasts.csv","calibration.png","market.png","stress.png","risk.db"]:
        assert (out/file).stat().st_size>0
    run_id=summary["run_id"]
    assert read_summary(out/"risk.db",run_id)==summary
    client=TestClient(create_app(out/"risk.db"))
    assert client.get(f"/runs/{run_id}").json()==summary
    rows=client.get(f"/runs/{run_id}/forecasts?model=historical").json()
    assert len(rows)==summary["market"]["metrics"][0]["n"]
    assert all(row["model"]=="historical" for row in rows)
    assert client.get("/runs/unknown").status_code==404

def test_synthetic_reproducibility():
    a,x,p=synthetic_data(n=100,days=10,seed=2)
    b,y,q=synthetic_data(n=100,days=10,seed=2)
    assert a.equals(b) and x.equals(y) and p==q
