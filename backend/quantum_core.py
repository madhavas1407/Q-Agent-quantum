import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

def evaluate_cut_value(bitstring: str, edges: list) -> float:
    """Computes Max-Cut objective energy for a given quantum basis state."""
    n = len(bitstring)
    score = 0.0
    for u, v, w in edges:
        bit_u = int(bitstring[n - 1 - u])
        bit_v = int(bitstring[n - 1 - v])
        if bit_u != bit_v:
            score += w
    return score

def compute_exact_classical_optimum(num_qubits: int, edges: list) -> float:
    """Finds exact global maximum energy to benchmark quantum approximation ratio."""
    best = 0.0
    for i in range(2 ** num_qubits):
        b_str = format(i, f"0{num_qubits}b")
        val = evaluate_cut_value(b_str, edges)
        if val > best:
            best = val
    return best if best > 0 else 1.0

def build_qaoa_circuit(num_qubits: int, edges: list, gammas: list, betas: list) -> QuantumCircuit:
    """Constructs a p-layer parameterized QAOA Quantum Circuit."""
    p = len(gammas)
    qc = QuantumCircuit(num_qubits)

    for q in range(num_qubits):
        qc.h(q)

    for layer in range(p):
        qc.barrier()
        for u, v, w in edges:
            qc.rzz(2 * gammas[layer] * w, u, v)
        for q in range(num_qubits):
            qc.rx(2 * betas[layer], q)

    return qc

def decode_partition(bitstring: str, node_labels: list) -> dict:
    n = len(bitstring)
    group_a, group_b = [], []
    for i, label in enumerate(node_labels):
        bit = bitstring[n - 1 - i]
        if bit == "0":
            group_a.append(label)
        else:
            group_b.append(label)
    return {"Cluster_0": group_a, "Cluster_1": group_b}

def run_autonomous_qaoa(num_qubits: int, edges: list, node_labels: list) -> dict:
    """Runs QAOA with COBYLA variational optimization and keeps the highest-accuracy depth."""
    optimal_classical = compute_exact_classical_optimum(num_qubits, edges)
    self_rectify_logs = []
    best_result = None
    highest_ratio = -1.0

    for p_layers in [1, 2, 3]:
        energy_trace = []

        def cost_function(params):
            gammas = params[:p_layers]
            betas = params[p_layers:]
            qc = build_qaoa_circuit(num_qubits, edges, gammas, betas)
            sv = Statevector.from_instruction(qc)
            probs = sv.probabilities_dict()
            expected_cut = sum(prob * evaluate_cut_value(b_str, edges) for b_str, prob in probs.items())
            energy_trace.append(round(float(expected_cut), 4))
            return -expected_cut

        init_gammas = np.linspace(0.2, 0.8, p_layers)
        init_betas = np.linspace(0.7, 0.2, p_layers)
        init_params = np.concatenate([init_gammas, init_betas])

        opt = minimize(cost_function, init_params, method="COBYLA", options={"maxiter": 85})

        opt_gammas = opt.x[:p_layers]
        opt_betas = opt.x[p_layers:]
        final_qc = build_qaoa_circuit(num_qubits, edges, opt_gammas, opt_betas)
        final_probs = Statevector.from_instruction(final_qc).probabilities_dict()

        sorted_states = sorted(final_probs.items(), key=lambda x: x[1], reverse=True)
        top_states = [
            {
                "bitstring": f"|{state}⟩",
                "raw_bits": state,
                "probability": round(float(prob) * 100, 2),
                "energy": evaluate_cut_value(state, edges)
            }
            for state, prob in sorted_states[:5]
        ]

        winning_raw = top_states[0]["raw_bits"]
        winning_energy = top_states[0]["energy"]
        approx_ratio = winning_energy / optimal_classical

        current_result = {
            "p_layers": p_layers,
            "approx_ratio": round(approx_ratio, 4),
            "optimal_classical_energy": optimal_classical,
            "quantum_achieved_energy": winning_energy,
            "circuit_diagram": str(final_qc.draw(output="text", fold=100)),
            "gate_counts": dict(final_qc.count_ops()),
            "top_states": top_states,
            "energy_convergence": energy_trace[-12:],
            "partition_groups": decode_partition(winning_raw, node_labels)
        }

        if approx_ratio > highest_ratio:
            highest_ratio = approx_ratio
            best_result = current_result

        if approx_ratio >= 0.85:
            self_rectify_logs.append({
                "layer_depth": p_layers,
                "status": "CONVERGED",
                "message": f"QAOA Circuit (p={p_layers}) converged with {round(approx_ratio*100, 1)}% approximation ratio."
            })
            break
        else:
            next_msg = f"Self-tuning circuit depth to p={p_layers+1}..." if p_layers < 3 else f"Retaining best circuit depth p={best_result['p_layers']} ({round(highest_ratio*100, 1)}%)."
            self_rectify_logs.append({
                "layer_depth": p_layers,
                "status": "RECTIFYING",
                "message": f"Layer p={p_layers} reached {round(approx_ratio*100, 1)}% accuracy. {next_msg}"
            })

    best_result["tuning_logs"] = self_rectify_logs
    return best_result