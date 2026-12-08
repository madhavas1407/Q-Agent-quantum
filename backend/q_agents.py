import os
import time
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from backend.quantum_core import run_autonomous_qaoa
from backend.database import log_quantum_run

load_dotenv()

class GraphEdge(BaseModel):
    u: int
    v: int
    weight: float

class HamiltonianGraphSchema(BaseModel):
    problem_title: str
    hamiltonian_summary: str
    num_qubits: int = Field(ge=3, le=8)
    node_labels: list[str]
    edges: list[GraphEdge]

def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or "paste_cheyandi" in api_key:
        raise RuntimeError("Please paste your valid GEMINI_API_KEY inside the .env file and save it.")
    return genai.Client(api_key=api_key)

def call_gemini_resilient(client, contents: str, config=None):
    """503 High Demand / Rate Limit vaste automatic ga retry & backup models vaduthundi."""
    models_to_try = ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-flash-lite"]
    last_err = None
    for model_name in models_to_try:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config
                )
            except Exception as e:
                last_err = e
                err_str = str(e)
                if "503" in err_str or "429" in err_str or "UNAVAILABLE" in err_str:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise e
    raise RuntimeError(f"All AI models temporarily busy. Please retry in a few seconds. ({last_err})")

def execute_hybrid_quantum_solver(problem_statement: str) -> dict:
    start_time = time.time()
    client = get_gemini_client()

    # AGENT 1: Hamiltonian & Graph Architect Agent
    arch_prompt = f"""
    You are a Quantum Computing Architect. Convert this real-world optimization/partitioning problem into a weighted Ising Max-Cut Graph for QAOA execution.
    Rules:
    - Use between 4 and 7 qubits (nodes).
    - Every edge (u, v) must have 0 <= u < v < num_qubits and weight > 0.
    - Provide meaningful short names in node_labels (length == num_qubits).

    Problem Statement: {problem_statement}
    """
    arch_res = call_gemini_resilient(
        client,
        contents=arch_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=HamiltonianGraphSchema,
            temperature=0.2
        )
    )
    graph_data = HamiltonianGraphSchema.model_validate_json(arch_res.text)
    edges_tuple = [(e.u, e.v, e.weight) for e in graph_data.edges]

    # QUANTUM STAGE: Qiskit QAOA Circuit Execution & Self-Tuning Loop
    quantum_output = run_autonomous_qaoa(
        num_qubits=graph_data.num_qubits,
        edges=edges_tuple,
        node_labels=graph_data.node_labels
    )

    # AGENT 2: Quantum Physicist & Solution Interpreter Agent
    physicist_prompt = f"""
    You are a Quantum Algorithm Researcher. Explain the QAOA simulation results concisely in 3 crisp bullet points:
    1. Quantum State & Entanglement Behavior (mention winning state {quantum_output['top_states'][0]['bitstring']} and {quantum_output['top_states'][0]['probability']}% probability)
    2. Real-World Optimal Decision (explain Cluster_0 vs Cluster_1 mapping: {quantum_output['partition_groups']})
    3. Approximation Ratio & Circuit Depth Significance (p={quantum_output['p_layers']} layers, {round(quantum_output['approx_ratio']*100, 1)}% optimal)

    Problem: {problem_statement}
    """
    phys_res = call_gemini_resilient(client, contents=physicist_prompt)

    duration = time.time() - start_time
    log_quantum_run(
        problem=graph_data.problem_title,
        qubits=graph_data.num_qubits,
        layers=quantum_output["p_layers"],
        ratio=quantum_output["approx_ratio"],
        state=quantum_output["top_states"][0]["bitstring"],
        duration=duration
    )

    return {
        "title": graph_data.problem_title,
        "hamiltonian_summary": graph_data.hamiltonian_summary,
        "num_qubits": graph_data.num_qubits,
        "node_labels": graph_data.node_labels,
        "edges": edges_tuple,
        "quantum": quantum_output,
        "physicist_analysis": phys_res.text,
        "duration_sec": round(duration, 2)
    }