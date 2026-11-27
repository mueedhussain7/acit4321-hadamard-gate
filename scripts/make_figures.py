"""Generate report figures in figures/ (PDF + PNG).

Usage:  python scripts/make_figures.py          (landscape grid cached in results/)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from hadamard.cost import cost
from hadamard.dynamics import T_FINAL, propagate
from hadamard.optimize import gradient_descent

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

# Palette: categorical (fixed order) and single-hue blue sequential ramp
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10, "axes.titlesize": 11,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 2, "legend.frameon": False, "savefig.bbox": "tight",
})

STARTS = [(0.25, 0.25), (1.0, 1.0), (2.0, 1.5), (0.75, 2.0), (-1.0, 0.5), (0.5, 3.0)]


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


def landscape(n=121, eps_lim=(-1.5, 3.5), om_lim=(-2.0, 4.0)):
    f = RES / f"landscape_{n}.npz"
    if f.exists():
        d = np.load(f)
        return d["E"], d["O"], d["C"]
    e, o = np.linspace(*eps_lim, n), np.linspace(*om_lim, n)
    E, O = np.meshgrid(e, o)
    C = np.array([[cost(a, b, rtol=1e-8, atol=1e-10) for a in e] for b in o])
    np.savez(f, E=E, O=O, C=C)
    return E, O, C


def main():
    runs = [gradient_descent(x0) for x0 in STARTS]
    best = runs[0]
    eps, Om = best.x

    # --- Fig 1: cost landscape with descent paths ---------------------------
    E, O, C = landscape()
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.grid(False)
    pc = ax.pcolormesh(E, O, np.log10(np.clip(C, 1e-6, None)), cmap=SEQ.reversed(),
                       shading="auto", rasterized=True)
    cb = fig.colorbar(pc, ax=ax, pad=0.02)
    cb.set_label(r"$\log_{10} C(\epsilon,\Omega)$")
    cb.outline.set_visible(False)
    for i, (r, col) in enumerate(zip(runs, SERIES)):
        p = np.array(r.path)
        ax.plot(p[:, 0], p[:, 1], color="white", lw=3.5, zorder=2)
        ax.plot(p[:, 0], p[:, 1], color=col, lw=2, zorder=3,
                label=f"start {STARTS[i]}")
        ax.plot(*p[0], "o", ms=8, mfc=col, mec="white", mew=1.5, zorder=4)
        ax.plot(*p[-1], "*", ms=13, mfc=col, mec="white", mew=1.2, zorder=4)
    ax.set_xlim(E.min(), E.max()); ax.set_ylim(O.min(), O.max())
    ax.set_xlabel(r"$\epsilon$"); ax.set_ylabel(r"$\Omega$")
    ax.set_title("Cost landscape and gradient-descent paths")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8.5,
              handlelength=1.5, title="circle = start, star = end", title_fontsize=8.5)
    save(fig, "fig1_landscape")

    # --- Fig 2: convergence -------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for i, (r, col) in enumerate(zip(runs, SERIES)):
        ax.semilogy(r.costs, color=col, label=f"start {STARTS[i]}")
    ax.axhline(1e-10, color=MUTED, lw=1, ls="--")
    ax.text(ax.get_xlim()[1], 1e-10, " stopping\n threshold", va="center", fontsize=8, color=MUTED)
    ax.set_xlabel("iteration"); ax.set_ylabel(r"$C(\epsilon,\Omega)$")
    ax.set_title("Convergence of gradient descent")
    ax.legend(fontsize=8.5, ncol=2)
    save(fig, "fig2_convergence")

    # --- Fig 3: populations during the gate (start in |0>) ------------------
    t = np.linspace(0, T_FINAL, 800)
    U_t = propagate(eps, Om, t_eval=t).y.reshape(2, 2, -1)
    psi = U_t[:, 0, :]                       # evolution of |0> = first column
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.plot(t, abs(psi[0]) ** 2, color=SERIES[0], label=r"$|\langle 0|\chi(t)\rangle|^2$")
    ax.plot(t, abs(psi[1]) ** 2, color=SERIES[1], label=r"$|\langle 1|\chi(t)\rangle|^2$")
    ax.axhline(0.5, color=MUTED, lw=1, ls="--")
    ax.set_xticks(np.arange(0, 5) * np.pi, ["0", r"$\pi$", r"$2\pi$", r"$3\pi$", r"$4\pi$"])
    ax.set_xlim(0, T_FINAL); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("t"); ax.set_ylabel("population")
    ax.set_title(rf"Populations, initial state $|0\rangle$ ($\epsilon^*={eps:.4f}$, $\Omega^*={Om:.4f}$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, "fig3_populations")

    # --- Fig 4: Bloch-sphere trajectories of |0> and |1> --------------------
    def bloch(v):
        a, b = v
        return 2 * np.real(np.conj(a) * b), 2 * np.imag(np.conj(a) * b), abs(a) ** 2 - abs(b) ** 2

    fig = plt.figure(figsize=(5.2, 5.0))
    ax = fig.add_subplot(projection="3d")
    u, v = np.mgrid[0:2 * np.pi:25j, 0:np.pi:13j]
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v),
                      color=GRID, lw=0.4)
    for k, lab in [((1.25, 0, 0), "x"), ((0, 1.25, 0), "y"), ((0, 0, 1.25), "z")]:
        ax.plot(*zip((0, 0, 0), k), color=MUTED, lw=0.8)
        ax.text(*k, lab, color=INK)
    for pos, lab in [((0, 0, 1.12), r"$|0\rangle$"), ((0, 0, -1.2), r"$|1\rangle$"),
                     ((1.12, 0, 0.08), r"$|+\rangle$"), ((-1.15, 0, 0.08), r"$|-\rangle$")]:
        ax.text(*pos, lab, color=INK, fontsize=11)
    for col_idx, name, colr in [(0, r"$|0\rangle \to |+\rangle$", SERIES[0]),
                                (1, r"$|1\rangle \to |-\rangle$", SERIES[1])]:
        x, y, z = bloch(U_t[:, col_idx, :])
        ax.plot(x, y, z, color=colr, lw=1.6, label=name)
        ax.scatter(x[0], y[0], z[0], color=colr, s=40, marker="o", edgecolor="white")
        ax.scatter(x[-1], y[-1], z[-1], color=colr, s=110, marker="*", edgecolor="white")
    ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()
    ax.view_init(elev=22, azim=35)
    ax.set_title("Bloch-sphere trajectories during the gate", pad=0)
    ax.set_zlim(-1, 1); ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=2, title="circle = t=0, star = t=T", title_fontsize=8.5)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.95)
    save(fig, "fig4_bloch")


if __name__ == "__main__":
    main()
