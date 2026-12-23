"""Step 3: draw both figures from the CSV files in results/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from molecules import CHEMICAL_ACCURACY
from run_curves import RESULTS

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.labelsize": 11,
                     "axes.titlesize": 11, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 200})
LABEL = {"H2": "H$_2$", "LiH": "LiH"}
GREY, BLUE, ORANGE = "#5F6670", "#1F5FA8", "#C4580A"
FLOOR = 1e-3                    # mHa; smaller errors are drawn at this value


def accuracy_line(ax):
    ax.axhline(CHEMICAL_ACCURACY, color=GREY, lw=1, ls=":", zorder=0,
               label="chemical accuracy (1.6 mHa)")


def bond_curves():
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.4), sharex="col", layout="constrained",
                             height_ratios=(1.25, 1))
    for column, name in enumerate(LABEL):
        data = pd.read_csv(RESULTS / f"curve_{name}.csv")
        x = data.distance_angstrom
        top, bottom = axes[:, column]
        top.plot(x, data.fci, color="black", lw=2, label="exact (full CI)")
        top.plot(x, data.hf, color=ORANGE, lw=1.8, ls="--", label="Hartree-Fock")
        top.plot(x, data.vqe, "o", ms=5, mfc="white", mec=BLUE, mew=1.4, label="VQE")
        top.set_title(f"{LABEL[name]}: Hartree-Fock fails as the bond breaks")
        styles = {"hf": (ORANGE, "--", None, "Hartree-Fock"),
                  "ccsd": (GREY, "-", "s", "CCSD"), "vqe": (BLUE, "-", "o", "VQE")}
        for method, (colour, line, marker, label) in styles.items():
            bottom.plot(x, data[f"{method}_error_mHa"].abs().clip(lower=FLOOR), color=colour,
                        ls=line, marker=marker, ms=4, mfc="white", lw=1.4,
                        label=label if method == "ccsd" else None)
        accuracy_line(bottom)
        bottom.set(yscale="log", ylim=(FLOOR * 0.6, 900), xlabel="bond length (Å)",
                   yticks=[1e-3, 1e-2, 1e-1, 1, 10, 100],
                   yticklabels=["<0.001", "0.01", "0.1", "1", "10", "100"])
        for ax in (top, bottom):
            ax.margins(x=0.04)
            ax.grid(axis="y", color="#E6E8EB", lw=0.7)
    axes[0, 0].set_ylabel("energy (hartree)")
    axes[1, 0].set_ylabel("error against full CI (mHa)")
    handles = [h for ax in axes[:, 0] for h in ax.get_legend_handles_labels()[0]]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, handlelength=2)
    fig.savefig(RESULTS / "bond_curves.png")
    return fig


def noise():
    shots = pd.read_csv(RESULTS / "shot_noise.csv")
    gates = pd.read_csv(RESULTS / "gate_errors.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True, layout="constrained")
    for name, colour, marker in (("H2", BLUE, "o"), ("LiH", ORANGE, "s")):
        a, b = shots[shots.molecule == name], gates[gates.molecule == name]
        axes[0].plot(a.total_shots, a.typical_error_mHa, color=colour, marker=marker,
                     label=LABEL[name])
        axes[1].plot(b.error_per_cnot_qubit, b.error_mHa, color=colour, marker=marker)
    for ax in axes:
        accuracy_line(ax)
        ax.set(xscale="log", yscale="log")
        ax.grid(axis="y", color="#E6E8EB", lw=0.7)
    axes[0].set(title="Measuring: more shots, less error", ylabel="energy error (mHa)",
                xlabel="total number of shots", yticks=[0.1, 1, 10, 100, 1000],
                yticklabels=["0.1", "1", "10", "100", "1000"])
    axes[1].set(title="Gates: small faults add up", xlabel="error after each CNOT, per qubit")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.savefig(RESULTS / "noise.png")
    return fig


if __name__ == "__main__":
    bond_curves()
    noise()
