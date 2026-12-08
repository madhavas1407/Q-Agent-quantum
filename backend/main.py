from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from backend.q_agents import execute_hybrid_quantum_solver
from backend.database import init_db, get_recent_runs

app = FastAPI(title="Q-Agent Hybrid Quantum-Classical API", version="2.1.0")

@app.on_event("startup")
def startup():
    init_db()

class SolveRequest(BaseModel):
    problem_statement: str
    ibm_token: Optional[str] = None

@app.get("/api/status")
def get_status():
    return {
        "status": "online",
        "backend": "Qiskit 2.6 + IBM Quantum QPU Ready"
    }

@app.post("/api/solve-quantum")
def solve_quantum(req: SolveRequest):
    try:
        return execute_hybrid_quantum_solver(req.problem_statement, req.ibm_token)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/history")
def history():
    return {"runs": get_recent_runs(20)}

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")