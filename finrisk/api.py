"""Read-only local validation API."""
from pathlib import Path
from fastapi import FastAPI, HTTPException
from .store import read_summary, read_forecasts

def create_app(db_path):
    app=FastAPI(title="FinRisk validation",version="0.1.0")
    def summary(run_id):
        if not Path(db_path).is_file(): raise HTTPException(404,"Database not initialized")
        value=read_summary(db_path,run_id)
        if value is None: raise HTTPException(404,"Unknown run")
        return value
    @app.get("/runs/{run_id}")
    def get_run(run_id:str): return summary(run_id)
    @app.get("/runs/{run_id}/forecasts")
    def forecasts(run_id:str,model:str|None=None):
        summary(run_id)
        return read_forecasts(db_path,run_id,model)
    return app
