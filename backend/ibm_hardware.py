from qiskit import QuantumCircuit

def execute_on_real_ibm_qpu(qc: QuantumCircuit, ibm_token: str, shots: int = 1024) -> dict:
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    except ImportError:
        return {
            "status": "ERROR",
            "message": "qiskit-ibm-runtime package not installed. Run: pip install qiskit-ibm-runtime"
        }

    try:
        try:
            service = QiskitRuntimeService(channel="ibm_quantum_platform", token=ibm_token)
        except Exception:
            service = QiskitRuntimeService(token=ibm_token)

        backend = service.least_busy(operational=True, simulator=False)
        qc_meas = qc.copy()
        qc_meas.measure_all()

        pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
        isa_circuit = pm.run(qc_meas)

        sampler = Sampler(mode=backend)
        job = sampler.run([isa_circuit], shots=shots)
        job_id = job.job_id()
        pub_result = job.result()[0]
        counts = pub_result.data.meas.get_counts()

        sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5]
        top_hw_states = [
            {
                "bitstring": f"|{bits}⟩",
                "counts": int(cnt),
                "probability": round((cnt / shots) * 100, 2)
            }
            for bits, cnt in sorted_counts
        ]

        return {
            "status": "SUCCESS",
            "backend_name": backend.name,
            "num_backend_qubits": backend.num_qubits,
            "job_id": job_id,
            "shots": shots,
            "top_states": top_hw_states
        }
    except Exception as e:
        return {
            "status": "ERROR",
            "message": f"IBM QPU Execution Notice: {str(e)}"
        }