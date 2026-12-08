import sqlite3
from datetime import datetime

DB_PATH = "q_agent.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS quantum_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            problem_statement TEXT NOT NULL,
            num_qubits INTEGER NOT NULL,
            circuit_layers INTEGER NOT NULL,
            approx_ratio REAL NOT NULL,
            winning_state TEXT NOT NULL,
            duration_sec REAL NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def log_quantum_run(problem: str, qubits: int, layers: int, ratio: float, state: str, duration: float):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO quantum_runs (problem_statement, num_qubits, circuit_layers, approx_ratio, winning_state, duration_sec, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (problem, qubits, layers, round(ratio * 100, 2), state, round(duration, 2), datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()

def get_recent_runs(limit: int = 15):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM quantum_runs ORDER BY id DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows