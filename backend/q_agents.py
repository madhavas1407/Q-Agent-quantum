import os
import time
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from backend.quantum_core import (
    run_autonomous_qaoa,
    run_autonomous_vqe,
    run_autonomous_grover,
    run_autonomous_qnn
)
from backend.database import log_quantum_run
from backend.ibm_hardware import execute_on_real_ibm_qpu

load_dotenv()

class GraphEdge(BaseModel):
    u: int
    v: int
    weight: float

class PauliTerm(BaseModel):
    pauli: str
    coeff: float

class QuantumRouterSchema(BaseModel):
    algorithm: Literal["QAOA", "VQE", "GROVER", "QNN"]
    problem_title: str
    hamiltonian_summary: str
    num_qubits: int = Field(ge=3, le=7)
    node_labels: list[str] = []
    edges: list[GraphEdge] = []
    pauli_terms: list[PauliTerm] = []
    system_metadata: list[str] = []
    target_bitstring: str = ""
    target_description: str = ""
    search_space_label: str = ""
    qnn_dataset: Literal["circles", "xor", "fraud"] = "circles"

def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or "paste_cheyandi" in api_key:
        raise RuntimeError("GEMINI_API_KEY missing in environment variables.")
    return genai.Client(api_key=api_key)

def call_gemini_resilient(client, contents: str, config=None):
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
    raise RuntimeError(f"AI models temporarily busy. Please retry. ({last_err})")

def execute_hybrid_quantum_solver(problem_statement: str, ibm_token: str | None = None) -> dict:
    start_time = time.time()
    client = get_gemini_client()

    arch_prompt = f"""
    You are an Autonomous Quantum Computing Architect. Analyze the user's problem and choose the optimal quantum algorithm:
    1. Choose "QNN" if the problem involves Quantum Machine Learning, training a Quantum Neural Network, classifying data clusters, XOR parity, or fraud anomaly detection.
       - Set num_qubits = 4.
       - Set qnn_dataset to "circles" (radial boundaries), "xor" (quadrant parity), or "fraud" (anomaly ring).
    2. Choose "VQE" if the problem involves drug molecule discovery, chemical bonds, ground-state energy, eigenvalues, or physics Hamiltonians (H2, LiH, BeH2).
       - Set num_qubits between 3 and 4.
       - Provide 4 to 6 valid Pauli strings in pauli_terms (each string length == num_qubits, using ONLY I, X, Y, Z) and realistic Hartree coefficients.
       - Provide system_metadata (e.g. ["Molecule: H2", "Bond Length: 0.735 A", "Mapping: Jordan-Wigner"]).
    3. Choose "GROVER" if the problem involves cryptographic analysis, searching an unstructured database, or finding a secret key.
       - Set num_qubits between 3 and 5.
       - Provide target_bitstring of exact length num_qubits (only '0' and '1'), target_description, and search_space_label.
    4. Choose "QAOA" for global logistics routing, combinatorial optimization, graph partitioning, scheduling, or power grids.
       - Set num_qubits between 4 and 7.
       - Provide node_labels (length == num_qubits) and weighted edges (0 <= u < v < num_qubits, weight > 0).

    Problem Statement: {problem_statement}
    """

    arch_res = call_gemini_resilient(
        client,
        contents=arch_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=QuantumRouterSchema,
            temperature=0.2
        )
    )
    plan = QuantumRouterSchema.model_validate_json(arch_res.text)
    n = plan.num_qubits

    if plan.algorithm == "QNN":
        n = 4
        quantum_output = run_autonomous_qnn(plan.qnn_dataset)
    elif plan.algorithm == "VQE":
        clean_terms = []
        for term in plan.pauli_terms:
            p_clean = "".join(c if c in "IXYZ" else "I" for c in term.pauli.upper())
            p_clean = (p_clean + "I" * n)[:n]
            clean_terms.append((p_clean, float(term.coeff)))
        if not clean_terms:
            clean_terms = [("Z" * n, -1.05), ("X" + "I" * (n - 1), 0.39)]
        quantum_output = run_autonomous_vqe(n, clean_terms, plan.system_metadata)
    elif plan.algorithm == "GROVER":
        n_grover = min(max(n, 3), 5)
        bits = "".join(c if c in "01" else "1" for c in plan.target_bitstring)
        bits = (bits + "10101")[:n_grover]
        quantum_output = run_autonomous_grover(
            n_grover,
            bits,
            plan.target_description or "Target Key State",
            plan.search_space_label or f"{2**n_grover}-Entry Quantum Register"
        )
        n = n_grover
    else:
        labels = plan.node_labels[:n]
        while len(labels) < n:
            labels.append(f"Hub_{len(labels)}")
        edges_tuple = [(e.u, e.v, max(0.1, e.weight)) for e in plan.edges if 0 <= e.u < e.v < n]
        if not edges_tuple:
            edges_tuple = [(i, (i + 1) % n, 1.0) for i in range(n)]
        quantum_output = run_autonomous_qaoa(n, edges_tuple, labels)

    qc_obj = quantum_output.pop("_qc_obj", None)
    if ibm_token and ibm_token.strip() and qc_obj is not None:
        quantum_output["ibm_qpu"] = execute_on_real_ibm_qpu(qc_obj, ibm_token.strip())

    physicist_prompt = f"""
    You are a Quantum Algorithm Researcher. Explain the {quantum_output['algorithm']} simulation results in 3 crisp bullet points:
    1. Quantum State & Bloch Vector Entanglement (mention winning state {quantum_output['top_states'][0]['bitstring']} at {quantum_output['top_states'][0]['probability']}% probability)
    2. Real-World Optimal Output (summarize: {quantum_output['solution_mapping']})
    3. Decoherence Mitigation & Circuit Performance ({quantum_output['metric_summary']})

    Problem: {problem_statement}
    Formatting rule: Do NOT use LaTeX dollar signs ($) or markdown asterisks (**). Use clean plain text and Unicode symbols like |0101⟩.
    """
    phys_res = call_gemini_resilient(client, contents=physicist_prompt)

    duration = time.time() - start_time
    log_quantum_run(
        problem=f"[{quantum_output['algorithm']}] {plan.problem_title}",
        qubits=n,
        layers=quantum_output["p_layers"],
        ratio=quantum_output["approx_ratio"],
        state=quantum_output["top_states"][0]["bitstring"],
        duration=duration
    )

    return {
        "title": plan.problem_title,
        "hamiltonian_summary": plan.hamiltonian_summary,
        "num_qubits": n,
        "quantum": quantum_output,
        "physicist_analysis": phys_res.text,
        "duration_sec": round(duration, 2)
    }