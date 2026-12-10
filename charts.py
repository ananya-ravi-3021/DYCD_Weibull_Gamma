import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

# Charts for the analysis. run_analysis.py computes the numbers and calls these functions to draw them.

series_colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8})

# Chart 1: probability still unpaid over time, one line per program
# survival_curves_by_program maps a program name to its S(t) values on week_grid
def plot_survival_curves(week_grid, survival_curves_by_program, output_path, start_fiscal_year):
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for curve_index, (program_name, survival_curve) in enumerate(survival_curves_by_program.items()):
        axis.plot(week_grid, survival_curve, color=series_colors[curve_index], linewidth=2, label=program_name)
    axis.axhline(0.10, color="#888888", linestyle="--", linewidth=1)
    axis.text(week_grid[-1], 0.115, "10% still unpaid", color="#555555", ha="right", fontsize=9)
    axis.set_xlabel("Weeks since contract start")
    axis.set_ylabel("Probability still unpaid, S(t)")
    axis.set_ylim(0, 1.02)
    axis.set_title(f"Time to first payment by program, starts FY{start_fiscal_year}\n(returning provider, not registered at start, median-size, 1-year contract)", loc="left", fontsize=11)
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

# Chart 4: share of test contracts paid within the 50%, 75% and 90% horizons, one panel per horizon
# a dot is the share paid within the horizon; a line to an open dot shows the range when some unpaid
# contracts have not reached the horizon yet; the dashed line is the target the model is aiming for
def plot_coverage_by_horizon(coverage_by_horizon, testing_label, output_path):
    overall_row = coverage_by_horizon[coverage_by_horizon["program_group"] == "All programs"]
    program_rows = coverage_by_horizon[coverage_by_horizon["program_group"] != "All programs"].sort_values("contracts", ascending=False)
    ordered_rows = list(overall_row.to_dict("records")) + list(program_rows.to_dict("records"))
    row_labels = [f"{row['program_group']} (n={row['contracts']})" for row in ordered_rows]
    row_positions = list(range(len(ordered_rows)))

    figure, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
    for axis, target_percent in zip(axes, [50, 75, 90]):
        axis.set_axisbelow(True)
        axis.axvline(target_percent, color="#555555", linestyle="--", linewidth=1.3, zorder=1)
        for row_position, row in zip(row_positions, ordered_rows):
            coverage_low = row[f"coverage_{target_percent}_low"] * 100
            coverage_high = row[f"coverage_{target_percent}_high"] * 100
            has_range = round(coverage_high) > round(coverage_low)
            # a range narrower than 3 points is only written in the label (the two dots would overlap)
            if coverage_high - coverage_low >= 3:
                axis.plot([coverage_low, coverage_high], [row_position, row_position], color="#2a78d6", linewidth=2, zorder=2)
                axis.scatter(coverage_high, row_position, s=60, color="white", edgecolor="#2a78d6", linewidth=2, zorder=3)
            value_label = f"{coverage_low:.0f}–{coverage_high:.0f}%" if has_range else f"{coverage_low:.0f}%"
            axis.scatter(coverage_low, row_position, s=60, color="#2a78d6", edgecolor="white", linewidth=2, zorder=4)
            axis.annotate(value_label, (coverage_high, row_position), textcoords="offset points", xytext=(8, -3), fontsize=8, color="#333333")
        axis.set_xlim(0, 128)
        axis.set_xticks([0, 25, 50, 75, 100])
        axis.set_xlabel("Paid within horizon (%)")
        axis.set_title(f"{target_percent}% horizon (target {target_percent}%)", loc="left", fontsize=10)
        axis.grid(axis="y", visible=False)
    axes[0].set_yticks(row_positions)
    axes[0].set_yticklabels(row_labels)
    axes[0].invert_yaxis()
    figure.suptitle(f"Test set ({testing_label}): share of contracts paid within each horizon\n"
                    "(dashed line = target; a line to an open dot = range while some contracts are still unpaid)",
                    x=0.01, ha="left", fontsize=11)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

# Chart 5: every covariate set compared on validation log-likelihood, training AIC and training BIC, one panel each
# the AIC and BIC axes are flipped so that further right is better in all three panels
# the best set in each panel is drawn in orange and labelled with its value; the chosen set's name is in bold
def plot_model_comparison(validation_table, chosen_set_name, output_path):
    set_names = list(validation_table["covariate_set"])
    row_positions = list(range(len(set_names)))
    panels = [
        ("validation_log_likelihood", "Validation log-likelihood", True),
        ("train_AIC", "Training AIC", False),
        ("train_BIC", "Training BIC", False),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(13, 0.36 * len(set_names) + 1.6), sharey=True)
    for axis, (column_name, panel_title, higher_is_better) in zip(axes, panels):
        values = list(validation_table[column_name])
        best_position = values.index(max(values) if higher_is_better else min(values))
        value_span = max(values) - min(values)
        for row_position, value in zip(row_positions, values):
            is_best = row_position == best_position
            axis.scatter(value, row_position, s=60, color="#eb6834" if is_best else "#2a78d6", edgecolor="white", linewidth=2, zorder=3)
            if is_best:
                axis.annotate(f"best: {value:,.1f}", (value, row_position), textcoords="offset points", xytext=(-8, -3),
                              ha="right", fontsize=8, color="#333333")
        axis.set_xlim(min(values) - 0.08 * value_span, max(values) + 0.08 * value_span)
        if not higher_is_better:
            axis.invert_xaxis()
        axis.set_axisbelow(True)
        axis.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda tick_value, _: f"{tick_value:,.0f}"))
        axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        axis.set_xlabel("better →", fontsize=9, color="#555555")
        axis.set_title(f"{panel_title}\n({'higher' if higher_is_better else 'lower'} is better)", loc="left", fontsize=10)
    axes[0].set_yticks(row_positions)
    axes[0].set_yticklabels(set_names)
    for tick_label in axes[0].get_yticklabels():
        if tick_label.get_text() == chosen_set_name:
            tick_label.set_fontweight("bold")
    axes[0].invert_yaxis()
    figure.suptitle("Model comparison: validation log-likelihood against training AIC and BIC (chosen model in bold)", x=0.01, ha="left", fontsize=11)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
