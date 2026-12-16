from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_isotherm(
    fugacity: np.ndarray,
    uptake: np.ndarray,
    uptake_sd: np.ndarray,
    pi_list: np.ndarray,
    conversion_factor: float,
    max_loading: int,
    p_sat=1e5,
    experimental_data_path=None,
    highlight_points=None,
    aditional_data: dict | None = None,
) -> tuple:

    if aditional_data is None:
        aditional_data = {}
    fig, ax = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[2, 1.2], sharey=False)

    ax[0].plot(
        fugacity / p_sat,
        uptake * conversion_factor,
        "-",
        lw=3,
        label="FLAMES",
        color="blue",
        alpha=0.5,
    )

    ax[0].fill_between(
        fugacity / p_sat,
        (uptake - uptake_sd) * conversion_factor,
        (uptake + uptake_sd) * conversion_factor,
        color="blue",
        alpha=0.2,
    )

    # ax[0].errorbar(fugacity / p_sat, uptake, yerr=uptake_sd, fmt='o', ecolor='blue', color='blue', label="TMMC Adsorption", alpha=0.5, capsize=2, markersize=3)

    if experimental_data_path is not None:
        exp_data = np.genfromtxt(experimental_data_path, delimiter=",").T
        if len(exp_data) == 2:
            ax[0].scatter(
                exp_data[0],
                exp_data[1],
                color="dimgrey",
                s=30,
                label="Experimental Data",
                zorder=10,
            )
        elif len(exp_data) >= 3:
            ax[0].errorbar(
                exp_data[0],
                exp_data[1],
                yerr=exp_data[2],
                fmt="-o",
                ecolor="grey",
                color="dimgrey",
                label="Experimental Data",
                alpha=0.5,
                capsize=2,
                markersize=5,
                zorder=10,
            )

    colors = ["red", "green", "orange", "blue"]
    for i, (key, data) in enumerate(aditional_data.items()):
        ax[0].plot(
            data["fugacity"] / p_sat,
            data["uptake_avg_log"] * conversion_factor,
            "-",
            lw=3,
            label=key,
            color=colors[i],
            alpha=0.5,
        )
        ax[0].fill_between(
            data["fugacity"] / p_sat,
            (data["uptake_avg_log"] - data["uptake_sd_log"]) * conversion_factor,
            (data["uptake_avg_log"] + data["uptake_sd_log"]) * conversion_factor,
            color=colors[i],
            alpha=0.2,
        )

    ax[0].set_xlabel("Pressure (bar)", fontsize=14)
    ax[0].set_ylabel("CO$_2$ uptake (mmol/g)", fontsize=14)

    color_list = ["red", "green", "orange", "blue"]

    if highlight_points is not None:
        # Find the index that is closer to the specified highlight points
        points_position = [
            np.argmin(np.abs(fugacity / p_sat - point)) for point in highlight_points
        ]

        for i, point in enumerate(points_position):
            ax[0].plot(
                fugacity[point] / p_sat,
                uptake[point] * conversion_factor,
                "o",
                color=color_list[i],
                markersize=5,
                zorder=10,
            )

        for i, point in enumerate(points_position):
            ax[1].barh(
                np.array(range(max_loading)) * conversion_factor,
                pi_list[point],
                label=f"P/P0 = {fugacity[point] / p_sat:.2f}",
                color=color_list[i],
                alpha=0.3,
                height=conversion_factor,
                edgecolor=color_list[i],
            )

    ax[0].set_xlim(1e-5, 1)

    ax[0].legend(framealpha=0, fontsize=10)

    ax[1].set_ylim(ax[0].get_ylim())
    # ax[1].set_xlim(0, 1)

    ax[1].legend(framealpha=0)

    ax[1].set_xlabel(r"Normalized MPD ($\Pi$)", fontsize=14)

    # Remove the top and right spines from both subplots
    for a in ax:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    ax[1].spines["left"].set_visible(False)

    # Turn off scientific notation for the x-axis of the second subplot
    ax[0].ticklabel_format(style="plain", axis="y")

    # Remove left ticks and labels from the second subplot
    ax[1].tick_params(axis="y", which="both", left=False, labelleft=False)

    ax[0].set_xticks(np.arange(1e-5, 1.0, 0.1))
    ax[0].minorticks_on()

    plt.tight_layout()

    return fig, ax
