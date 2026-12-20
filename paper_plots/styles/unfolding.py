"""Frozen plot_uncertainty_with_ratio from EveNet-private/downstreams/plotting/unfolding.py."""
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from pathlib import Path
import os


def plot_uncertainty_with_ratio(
        mtt_labels,
        pt_labels,
        xlabel,
        methods,
        ratio_baseline_name,
        p_dir: Path,
        save_name=None,
        ratio_baseline_min: float = -1.0,
        ratio_baseline_max: float = 1.0,
        ratio_y_label: str = "Ratio to baseline",
):
    def pad_step_data(data):
        data = np.array(data)
        padded_data = np.concatenate([[data[0]], data, [data[-1]]])
        padded_x = np.arange(-1, len(data) + 1)
        return padded_x, padded_data

    num_blocks = len(mtt_labels)
    bins_per_block = len(pt_labels)
    total_bins = num_blocks * bins_per_block
    x = np.arange(total_bins)
    x_labels = pt_labels * num_blocks

    # Find baseline method
    baseline_method = next((m for m in methods if m["name"] == ratio_baseline_name), None)
    if baseline_method is None:
        raise ValueError(f"Baseline method '{ratio_baseline_name}' not found in methods.")

    # Create figure
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(14, 7), sharex=True, height_ratios=[3, 1],
        gridspec_kw={"hspace": 0.0}
    )

    # --- Top panel: Uncertainty ---
    for method in methods:
        x_pad, y_pad = pad_step_data(method["data"])
        ax_top.step(x_pad, y_pad, where='mid', label=method["name"], color=method["color"], linewidth=2)

    for i in range(bins_per_block, total_bins, bins_per_block):
        ax_top.axvline(i - 0.5, color='black', linestyle='--', lw=1)

    max_val = max([max(m["data"]) for m in methods])
    for i, label in enumerate(mtt_labels):
        center = i * bins_per_block + bins_per_block / 2 - 0.5
        ax_top.text(center, max_val * 1.05, label, ha='center', fontsize=12)

    ax_top.set_ylabel("Relative uncertainty")
    ax_top.set_ylim(1.0, max_val * 1.15)
    # Drop the bottommost tick label ("1") to avoid colliding with the topmost
    # tick label of the ratio panel (e.g. ratio_baseline_max=0.15) at the
    # shared boundary (hspace=0.0).
    ax_top.yaxis.set_major_locator(mticker.MaxNLocator(prune="lower"))
    handles, labels = ax_top.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        frameon=False,
        ncol=min(len(methods), 5),
        fontsize=12,
        handlelength=1.5,
        columnspacing=1.0
    )

    # --- Bottom panel: Ratio ---
    max_ratio = -np.inf
    min_ratio = np.inf
    for method in methods:
        if method["name"] == ratio_baseline_name:
            continue
        ratio = - (method["data"] - baseline_method["data"]) / (baseline_method["data"] + 1e-6)

        r_x_pad, r_y_pad = pad_step_data(ratio)
        ax_bot.step(r_x_pad, r_y_pad, where='mid', color=method["color"], linewidth=2)

        for j, val in enumerate(ratio):
            if val < ratio_baseline_min:
                ax_bot.plot(x[j], ratio_baseline_min, marker='v', color=method["color"], markersize=8)
            elif val > ratio_baseline_max:
                ax_bot.plot(x[j], ratio_baseline_max, marker='^', color=method["color"], markersize=8)

        max_ratio = max(max_ratio, ratio.max())
        min_ratio = min(min_ratio, ratio.min())


    ax_bot.axhline(0.0, color='black', lw=1)
    ax_bot.set_ylabel(ratio_y_label)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(x_labels, rotation=45, ha='right')
    # Use the caller-specified bounds as hard limits so all variables share the
    # same y-axis range; out-of-range points are already drawn as ▲/▼ markers above.
    ax_bot.set_ylim(ratio_baseline_min, ratio_baseline_max)
    # Drop the topmost tick label so it does not collide with the "1" at the
    # bottom of the upper panel at the shared boundary.
    ax_bot.yaxis.set_major_locator(mticker.MaxNLocator(prune="upper"))
    print("min_ratio, max_ratio", min_ratio, max_ratio)

    for i in range(bins_per_block, total_bins, bins_per_block):
        ax_bot.axvline(i - 0.5, color='black', linestyle='--', lw=1)

    ax_bot.set_xlabel(xlabel)
    ax_bot.set_xlim(-0.5, total_bins - 0.5)
    # set log scale for y-axis
    # ax_bot.set_yscale('log')

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.86))
    if save_name:
        if not os.path.exists(p_dir / "uncertainty"):
            os.makedirs(p_dir / "uncertainty")
        plt.savefig(p_dir / "uncertainty" / save_name)
        plt.close()
    else:
        # Show the plot
        plt.show()
