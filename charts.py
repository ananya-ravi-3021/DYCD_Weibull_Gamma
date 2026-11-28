import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Charts for the analysis. run_analysis.py computes the numbers and calls these functions to draw them.

series_colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8})

# Chart 1: probability still unpaid over time, one line per program
# survival_curves_by_program maps a program name to its S(t) values on week_grid
def plot_survival_curves(week_grid, survival_curves_by_program, output_path):
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for curve_index, (program_name, survival_curve) in enumerate(survival_curves_by_program.items()):
        axis.plot(week_grid, survival_curve, color=series_colors[curve_index], linewidth=2, label=program_name)
    axis.axhline(0.10, color="#888888", linestyle="--", linewidth=1)
    axis.text(week_grid[-1], 0.115, "10% still unpaid", color="#555555", ha="right", fontsize=9)
    axis.set_xlabel("Weeks since contract start")
    axis.set_ylabel("Probability still unpaid, S(t)")
    axis.set_ylim(0, 1.02)
    axis.set_title("Time to first payment by program\n(returning provider, not registered at start, median-size, 1-year contract)", loc="left", fontsize=11)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

# Chart 2: predicted vs actual median wait on the test set, one dot per program
def plot_calibration_by_program(calibration_by_program, testing_label, output_path):
    figure, axis = plt.subplots(figsize=(6, 5.5))
    program_order = calibration_by_program.sort_values("contracts", ascending=False).index
    label_offsets = {"Neighborhood Development": (8, -12), "Summer Youth Employment": (8, 6)}
    for program_name in program_order:
        actual_value = calibration_by_program.loc[program_name, "actual_median_weeks"]
        predicted_value = calibration_by_program.loc[program_name, "predicted_median_weeks"]
        contract_count = calibration_by_program.loc[program_name, "contracts"]
        axis.scatter(actual_value, predicted_value, s=60, color="#2a78d6", edgecolor="white", linewidth=2, zorder=3)
        axis.annotate(f"{program_name} (n={contract_count})", (actual_value, predicted_value),
                      textcoords="offset points", xytext=label_offsets.get(program_name, (6, 4)), fontsize=8, color="#333333")
    axis_limit = max(calibration_by_program[["actual_median_weeks", "predicted_median_weeks"]].max()) * 1.15
    axis.plot([0, axis_limit], [0, axis_limit], color="#888888", linestyle="--", linewidth=1)
    axis.set_xlim(0, axis_limit)
    axis.set_ylim(0, axis_limit)
    axis.set_xlabel("Actual median wait (weeks)")
    axis.set_ylabel("Predicted median wait (weeks)")
    axis.set_title(f"Test set ({testing_label}): predicted vs actual by program", loc="left", fontsize=11)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

# Chart 3: expected shortfall against weeks of payroll held in reserve, one line per example contract
def plot_expected_shortfall(example_summaries, weekly_payroll, output_path):
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for example_index, example_summary in enumerate(example_summaries):
        example_shortfall = example_summary["shortfall_table"]
        axis.plot(example_shortfall["reserve_weeks"], example_shortfall["expected_shortfall_dollars"] / 1000,
                  color=series_colors[example_index], linewidth=2, marker="o", markersize=6, label=example_summary["example"])
    axis.set_xlabel("Weeks of payroll held in reserve")
    axis.set_ylabel("Expected shortfall ($ thousands)")
    axis.set_title(f"Expected extra cash needed if the reserve runs out (${weekly_payroll:,}/week payroll)", loc="left", fontsize=11)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
