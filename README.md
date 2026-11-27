# ACIT4321 – Construct the Hadamard Gate

Individual project for ACIT4321 Quantum Information Technology (Autumn 2026).

Find magnetic-field parameters (ε, Ω) such that a driven spin-½ qubit implements the Hadamard gate over T = 4π, by minimizing
C(ε, Ω) = 1 − |½ Tr(U_Had† U(ε, Ω))|² with gradient descent.

- `Construct_the_Hadamard_gate.pdf` – assignment description
- `exam_description.pdf` – exam/submission requirements

**Deadline:** 30 November 2026 (WISEflow).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Layout

- `src/hadamard/` – simulation and optimization code
- `tests/` – unit tests
- `figures/` – generated plots
