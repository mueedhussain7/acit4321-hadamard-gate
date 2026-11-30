# ACIT4321 – Constructing the Hadamard Gate

Individual project in ACIT4321 Quantum Information Technology (Autumn 2026).

The program simulates a spin-½ qubit in a steady magnetic field (strength ε) and an
oscillating field (strength Ω). It then uses gradient descent to find the values of ε and Ω
that make the qubit act as a Hadamard gate after the time T = 4π.

## Main result

The best values found were **ε\* = 0.29021** and **Ω\* = 0.36489**. With these values the gate
matches the Hadamard gate with a cost of about 6 × 10⁻¹¹ (average gate fidelity 0.99999999996).

![Cost landscape with gradient descent paths](figures/fig1_landscape.png)

## What you need

- Python 3.10 or newer (tested with Python 3.13)
- The packages NumPy, SciPy, Matplotlib and pytest (installed in step 2 below)

## How to run the code

**1. Get the code and create a virtual environment**

macOS / Linux:
```bash
git clone https://github.com/mueedhussain7/acit4321-hadamard-gate.git
cd acit4321-hadamard-gate
python3 -m venv .venv
source .venv/bin/activate
```

Windows:
```bash
git clone https://github.com/mueedhussain7/acit4321-hadamard-gate.git
cd acit4321-hadamard-gate
python -m venv .venv
.venv\Scripts\activate
```

**2. Install the packages and the project**
```bash
pip install -r requirements.txt
pip install -e .
```

**3. Run the tests**
```bash
pytest
```
All 26 tests should pass.

**4. Reproduce the results**
```bash
python scripts/run_optimization.py
python scripts/validate_gate.py
python scripts/make_figures.py
```

| Script | What it does | Time |
|---|---|---|
| `run_optimization.py` | Runs gradient descent from six starting points and prints where each run ends | a few seconds |
| `validate_gate.py` | Tests the best gate on four states and checks how the result changes with the settings and with small errors in ε and Ω | a few seconds |
| `make_figures.py` | Makes the four figures and saves them in `figures/` | about 1 minute the first time |

## What is in this repository

```
src/hadamard/
    dynamics.py    Hamiltonian and solver for the Schrödinger equation, gives the gate U(ε, Ω)
    cost.py        The cost function C(ε, Ω) that compares U with the Hadamard gate
    optimize.py    Gradient descent with the midpoint rule for the slope
scripts/           The three scripts above
tests/             Automated tests for the solver, the cost function and gradient descent
figures/           The four figures (PNG and PDF)
Construct_the_Hadamard_gate.pdf   The project assignment
exam_description.pdf              The exam requirements
requirements.txt   List of needed packages
pyproject.toml     Project settings
```

## Figures

| | |
|---|---|
| ![Convergence](figures/fig2_convergence.png) | ![Populations](figures/fig3_populations.png) |
| Cost after each step for the six runs | Chance of finding the qubit in \|0⟩ and \|1⟩ during the gate |

<p align="center">
  <img src="figures/fig4_bloch.png" alt="Bloch sphere" width="420"><br>
  Paths of |0⟩ and |1⟩ on the Bloch sphere during the gate
</p>
