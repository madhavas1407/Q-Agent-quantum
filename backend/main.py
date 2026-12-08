from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pathlib import Path
import os
from backend.database import init_db, get_recent_runs
from backend.q_agents import execute_hybrid_quantum_solver

app = FastAPI(title="Q-Agent Quantum-Classical Engine", version="1.0.0")

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

@app.on_event("startup")
def on_startup():
    init_db()

class QuantumQuery(BaseModel):
    problem_statement: str

@app.get("/")
def serve_app():
    return FileResponse(str(FRONTEND_DIR / "index.html"))

@app.get("/manifest.json")
def serve_manifest():
    return FileResponse(str(FRONTEND_DIR / "manifest.json"), media_type="application/manifest+json")

@app.get("/sw.js")
def serve_sw():
    return FileResponse(str(FRONTEND_DIR / "sw.js"), media_type="application/javascript")

@app.get("/icon.svg")
def serve_icon():
    return FileResponse(str(FRONTEND_DIR / "icon.svg"), media_type="image/svg+xml")

@app.get("/api/status")
def system_status():
    key = os.getenv("GEMINI_API_KEY", "")
    ready = bool(key) and "paste_cheyandi" not in key
    return {"status": "ONLINE", "env_secured": ready, "backend": "Qiskit 2.6 Statevector + FastAPI"}

@app.post("/api/solve-quantum")
def solve_quantum(req: QuantumQuery):
    if not req.problem_statement.strip():
        raise HTTPException(status_code=400, detail="Problem statement is required.")
    try:
        return execute_hybrid_quantum_solver(req.problem_statement)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/history")
def history():
    return {"runs": get_recent_runs()}