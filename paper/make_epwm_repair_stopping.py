"""Draw the exact repair price and room-count comparison."""
import json
import numpy as np
from make_epwm_figures import EV, GREY, BLUE, TEAL, RUST, GRID_COL, NAVY, plt, save


def main():
    results = json.loads((EV / "repair_stopping.json").read_text())
    noisy = [v["2"] for k, v in results["channels"].items() if k.startswith("noise_stale")]
    grid = noisy[0]["grid"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.2, 3.0))
    fig.subplots_adjust(left=.085, right=.976, bottom=.21, top=.82, wspace=.34)
    for key, name, color, ls in [
        ("stop", "Adaptive with stopping", TEAL, "-"),
        ("fixed", "Best committed schedule", BLUE, "--"),
        ("forced", "Adaptive, exactly 2 checks", RUST, "-."),
    ]:
        values = np.array([[r[key]["net"] for r in data["grid"]] for data in noisy])
        ax.plot([r["fee"] for r in grid], values.mean(0), label=name, color=color, ls=ls, lw=2)
    ax.axhline(.70, color=GREY, lw=1, ls=":")
    ax.axvline(.05, color=GREY, lw=.8, ls=":")
    ax.text(.079, .703, "Defer", ha="right", va="bottom", fontsize=9, color=GREY)
    ax.set(xlabel="Fee per check", ylabel="Expected net repair reward", xlim=(0, .08))
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("A   Decide whether to buy a check", loc="left", weight="bold", fontsize=12)
    rooms = np.arange(1, 25)
    val = np.mean([d["grid"][10]["stop"]["net"] for d in noisy])
    bx.plot(rooms, val - .40 / rooms, color=TEAL, lw=2, label="Buy a perfect map once")
    bx.axhline(.70, color=GREY, lw=1, ls=":", label="Defer in every room")
    bx.scatter([14], [val - .40 / 14], color=TEAL, zorder=3)
    bx.annotate("Break-even at 14 rooms", xy=(14, val - .40 / 14), xytext=(9.4, .63),
                arrowprops={"arrowstyle": "->", "color": GREY}, fontsize=9, color=NAVY)
    bx.set(xlabel="Independent rooms sharing the map", ylabel="Expected net reward per room",
           xlim=(1, 24), ylim=(.30, .74), xticks=(1, 6, 12, 18, 24))
    bx.set_title("B   Spread the fee across rooms", loc="left", weight="bold", fontsize=12)
    bx.legend(frameon=False, fontsize=9, loc="lower right")
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color=GRID_COL, alpha=.65)
    save(fig, "epwm_repair_stopping")


if __name__ == "__main__":
    main()
