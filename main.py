import csv  # Write per-angle or per-height measurement tables.
import math  # Use trigonometric and square-root helpers.
import re  # Extract trailing numbers for natural file sorting.
import statistics  # Compute standard deviations for the summary file.
from pathlib import Path  # Work with input and output folder paths.

import matplotlib  # Configure a non-GUI backend before importing pyplot.

matplotlib.use("Agg")  # Render PNG files without requiring a desktop Tk backend.

import matplotlib.pyplot as plt  # Render the graphs as PNG images.

OUTPUT_ROOT = Path("outputs")  # Root folder where generated files are stored.
G = 9.81  # Gravitational acceleration in meters per second squared.
HEIGHT_MODE_ANGLE_DEG = 45  # Fixed launch angle for the height-based mode.


def load_rows(path):  # Read one measurement file and keep only valid numeric rows.
    rows = []  # Accumulate parsed triples from the text file.
    for line in path.read_text().splitlines():  # Process the file one row at a time.
        parts = [item.strip() for item in line.split(",")[:3]]  # Keep the first three comma-separated values.
        if len(parts) != 3 or not all(parts):  # Skip incomplete or empty rows.
            continue
        try:
            rows.append(tuple(map(float, parts)))  # Convert the row to floats and store it.
        except ValueError:
            pass  # Ignore rows that contain non-numeric data.
    return rows  # Return the cleaned numeric rows.


def natural_key(path):  # Sort file names like 1, 2, 10 instead of 1, 10, 2.
    match = re.search(r"(\d+)$", path.stem)  # Look for a numeric suffix in the stem.
    return (path.stem[: match.start()] if match else path.stem, int(match.group(1)) if match else -1)


def mean_squared_error(values, fitted):  # Measure fit quality for a trendline.
    count = len(values)  # Keep the divisor explicit for readability.
    return sum((value - estimate) ** 2 for value, estimate in zip(values, fitted)) / count if count else 0.0  # Average the squared residuals.


def r_squared(values, fitted):  # Compute the coefficient of determination for a trendline.
    mean_value = statistics.mean(values)  # Use the sample mean as the baseline model.
    ss_res = sum((value - estimate) ** 2 for value, estimate in zip(values, fitted))  # Sum squared residuals from the fitted model.
    ss_tot = sum((value - mean_value) ** 2 for value in values)  # Sum squared deviations from the mean.
    return 1.0 - ss_res / ss_tot if ss_tot else 1.0  # Return a perfect score when all values are identical.


def linear_fit(x_values, y_values):  # Fit a straight line y = ax + b to the data.
    count = len(x_values)  # Count the available points.
    mean_x = statistics.mean(x_values)  # Compute the average x value.
    mean_y = statistics.mean(y_values)  # Compute the average y value.
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_values, y_values))  # Build the covariance term.
    denominator = sum((x - mean_x) ** 2 for x in x_values) or 1.0  # Prevent division by zero in the degenerate case.
    slope = numerator / denominator  # Solve for the best-fit slope.
    intercept = mean_y - slope * mean_x  # Solve for the best-fit intercept.
    fitted = [slope * x + intercept for x in x_values]  # Evaluate the fitted line at each observed x.
    return slope, intercept, fitted  # Return the coefficients and fitted values.


def quadratic_fit(x_values, y_values):  # Fit a parabola y = ax^2 + bx + c to the data.
    sx = sum(x_values)  # Sum x terms for the normal equations.
    sx2 = sum(x ** 2 for x in x_values)  # Sum x^2 terms for the normal equations.
    sx3 = sum(x ** 3 for x in x_values)  # Sum x^3 terms for the normal equations.
    sx4 = sum(x ** 4 for x in x_values)  # Sum x^4 terms for the normal equations.
    sy = sum(y_values)  # Sum y terms for the normal equations.
    sxy = sum(x * y for x, y in zip(x_values, y_values))  # Sum x*y terms for the normal equations.
    sx2y = sum((x ** 2) * y for x, y in zip(x_values, y_values))  # Sum x^2*y terms for the normal equations.
    matrix = [  # Assemble the 3x3 system for least-squares quadratic fitting.
        [sx4, sx3, sx2, sx2y],
        [sx3, sx2, sx, sxy],
        [sx2, sx, len(x_values), sy],
    ]
    for pivot_index in range(3):  # Solve the augmented matrix with Gaussian elimination.
        pivot = matrix[pivot_index][pivot_index] or 1.0  # Protect against a zero pivot in degenerate cases.
        for column in range(pivot_index, 4):  # Normalize the pivot row.
            matrix[pivot_index][column] /= pivot
        for row_index in range(3):  # Eliminate the pivot column from the other rows.
            if row_index == pivot_index:
                continue
            factor = matrix[row_index][pivot_index]
            for column in range(pivot_index, 4):
                matrix[row_index][column] -= factor * matrix[pivot_index][column]
    a, b, c = (matrix[index][3] for index in range(3))  # Read back the fitted coefficients.
    fitted = [a * x ** 2 + b * x + c for x in x_values]  # Evaluate the fitted parabola at each observed x.
    return a, b, c, fitted  # Return the coefficients and fitted values.


def estimate_actual_angle(rows):  # Estimate the launch angle from fitted horizontal and vertical motion.
    time_values = [row[0] for row in rows]  # Use the first column as time.
    x0 = rows[0][1]  # Use the first x-position as the displacement reference.
    x_values = [abs(row[1] - x0) for row in rows]  # Convert signed x coordinates into positive displacement.
    y_values = [row[2] for row in rows]  # Use the third column as vertical position.
    vx, _, _ = linear_fit(time_values, x_values)  # Estimate the horizontal velocity from the linear fit slope.
    _, vy, _, _ = quadratic_fit(time_values, y_values)  # Estimate the vertical velocity from the linear fit term of y(t).
    return math.degrees(math.atan2(vy, vx)) if vx or vy else 0.0  # Convert the velocity ratio into a launch angle in degrees.


def compute_angle_results(angle_dir, angle_deg):  # Calculate xmax and v0 for one angle folder.
    sin_2a = math.sin(math.radians(2 * angle_deg))  # Precompute sin(2*angle) for this folder.
    results = []  # Store one result row per text file.
    for path in sorted(angle_dir.glob("*.txt"), key=natural_key):  # Process each measurement file in stable order.
        rows = load_rows(path)  # Load the usable numeric rows from the file.
        if len(rows) < 2:  # Ignore files that do not contain enough data points.
            continue
        x0 = rows[0][1]  # Take the starting x-position from the first row.
        xmax = abs(min(r[1] for r in rows) - x0)  # Measure horizontal displacement from the start.
        v0 = math.sqrt(xmax * G / sin_2a) if sin_2a > 0 else 0.0  # Derive launch speed from the projectile-range equation.
        actual_angle = estimate_actual_angle(rows)  # Estimate the real launch angle from the tracked trajectory.
        results.append((path.stem, xmax, v0, actual_angle))  # Save the computed values for output.
    return results  # Return all valid measurements for this angle.


def compute_height_results(height_dir, height_cm):  # Calculate xmax and v0 for one height folder.
    height_m = height_cm / 100.0  # Convert the folder name from centimeters to meters for physics calculations.
    angle_rad = math.radians(HEIGHT_MODE_ANGLE_DEG)  # Use the fixed 45 degree launch angle.
    tan_a = math.tan(angle_rad)  # Reuse tan(alpha) from the derived range relation.
    cos_sq = math.cos(angle_rad) ** 2  # Reuse cos^2(alpha) from the derived range relation.
    results = []  # Store one result row per text file.
    for path in sorted(height_dir.glob("*.txt"), key=natural_key):  # Process each measurement file in stable order.
        rows = load_rows(path)  # Load the usable numeric rows from the file.
        if len(rows) < 2:  # Ignore files that do not contain enough data points.
            continue
        x0 = rows[0][1]  # Take the starting x-position from the first row.
        xmax = max(r[1] for r in rows) - x0  # Measure forward horizontal displacement because height-mode shots travel toward positive x.
        denominator = 2 * cos_sq * (height_m + xmax * tan_a)  # Derived denominator for solving v0 from measured range and launch height.
        v0 = math.sqrt(G * xmax ** 2 / denominator) if denominator > 0 else 0.0  # Solve the height-adjusted projectile equation for launch speed.
        actual_angle = estimate_actual_angle(rows)  # Estimate the real launch angle from the tracked trajectory.
        results.append((path.stem, xmax, v0, actual_angle))  # Save the computed values for output.
    return results  # Return all valid measurements for this height.


def write_csv(path, results):  # Save the per-file calculations in CSV form.
    with path.open("w", newline="") as file:  # Create the CSV output file.
        writer = csv.writer(file)  # Build a CSV writer for structured rows.
        writer.writerow(["file", "xmax_m", "v0_m_per_s", "actual_angle_deg"])  # Write the column headers.
        writer.writerows((name, f"{xmax:.6f}", f"{v0:.6f}", f"{actual_angle:.6f}") for name, xmax, v0, actual_angle in results)  # Write the per-file values.


def write_stats(path, results):  # Save standard deviations for xmax and v0 in a text file.
    xmax_values = [xmax for _, xmax, _, _ in results]  # Collect all range values.
    v0_values = [v0 for _, _, v0, _ in results]  # Collect all launch-speed values.
    angle_values = [actual_angle for _, _, _, actual_angle in results]  # Collect all estimated launch angles.
    xmax_mean = statistics.mean(xmax_values) if xmax_values else 0.0  # Compute the average measured range.
    v0_mean = statistics.mean(v0_values) if v0_values else 0.0  # Compute the average derived launch speed.
    angle_mean = statistics.mean(angle_values) if angle_values else 0.0  # Compute the average actual launch angle.
    xmax_std = statistics.stdev(xmax_values) if len(xmax_values) > 1 else 0.0  # Compute range spread.
    v0_std = statistics.stdev(v0_values) if len(v0_values) > 1 else 0.0  # Compute speed spread.
    lines = [  # Format a small plain-text summary for the folder.
        f"xmax_mean_m={xmax_mean:.6f}",
        f"v0_mean_m_per_s={v0_mean:.6f}",
        f"actual_angle_mean_deg={angle_mean:.6f}",
        f"xmax_standard_deviation_m={xmax_std:.6f}",
        f"v0_standard_deviation_m_per_s={v0_std:.6f}",
    ]
    path.write_text("\n".join(lines) + "\n")  # Write the summary text file.


def metric_series(results, value_index):  # Extract labels and values for one metric.
    labels = [row[0] for row in results]  # Use the file names as measurement identifiers.
    values = [row[value_index] for row in results]  # Pull out either xmax or v0 values.
    indices = list(range(1, len(results) + 1))  # Build sequential trial numbers for plotting.
    return labels, values, indices  # Return the pieces needed by the plotting helpers.


def save_figure(fig, path):  # Save a matplotlib figure and free its memory.
    fig.tight_layout()  # Reduce clipping around labels, legends, and titles.
    fig.savefig(path, format="png")  # Write the figure to disk as a PNG file.
    plt.close(fig)  # Release the figure after saving it.


def write_line_graph(path, title, y_label, labels, values, indices, color):  # Show how the metric changes across trials.
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)  # Create a wide canvas for ordered trial labels.
    ax.plot(indices, values, color=color, marker="o", linewidth=2)  # Connect the measurements in trial order.
    ax.set_title(title)  # Show which angle and metric the graph represents.
    ax.set_xlabel("trial number")  # Use the trial index on the horizontal axis.
    ax.set_ylabel(y_label)  # Label the measured quantity on the vertical axis.
    ax.set_xticks(indices, labels, rotation=35, ha="right")  # Show the source file under each trial.
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)  # Add a light grid for easier reading.
    save_figure(fig, path)  # Save the completed figure.


def write_scatter_graph(path, title, y_label, labels, values, indices, color):  # Show each trial as an independent point.
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)  # Create a wide canvas for the trial series.
    ax.scatter(indices, values, color=color, s=38, zorder=3)  # Plot one point per trial without connecting lines.
    ax.set_title(title)  # Show which angle and metric the graph represents.
    ax.set_xlabel("trial number")  # Use the trial index on the horizontal axis.
    ax.set_ylabel(y_label)  # Label the measured quantity on the vertical axis.
    ax.set_xticks(indices, labels, rotation=35, ha="right")  # Show the source file under each trial.
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)  # Add a light grid for easier reading.
    save_figure(fig, path)  # Save the completed figure.


def write_bar_graph(path, title, y_label, labels, values, color):  # Show trial values as bars for quick comparison.
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)  # Create a wide canvas for the bar chart.
    ax.bar(labels, values, color=color, alpha=0.85)  # Draw one bar per trial.
    ax.set_title(title)  # Show which angle and metric the graph represents.
    ax.set_xlabel("measurement file")  # Keep the original file name labels on the x-axis.
    ax.set_ylabel(y_label)  # Label the measured quantity on the vertical axis.
    ax.tick_params(axis="x", rotation=35, labelsize=8)  # Rotate dense file-name labels so they fit.
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.6)  # Add only horizontal grid lines for bar reading.
    save_figure(fig, path)  # Save the completed figure.


def write_histogram(path, title, x_label, values, color):  # Show the distribution of repeated measurements.
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)  # Create a compact canvas for the distribution view.
    bins = min(max(5, len(values) // 2), 12)  # Use a moderate number of bins for small experimental datasets.
    ax.hist(values, bins=bins, color=color, alpha=0.8, edgecolor="black")  # Plot the frequency distribution.
    ax.axvline(statistics.mean(values), color="#111827", linestyle="--", linewidth=1.5, label="mean")  # Mark the mean value.
    ax.set_title(title)  # Show which angle and metric the graph represents.
    ax.set_xlabel(x_label)  # Label the metric on the horizontal axis.
    ax.set_ylabel("frequency")  # Label the count of observations on the vertical axis.
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.6)  # Add horizontal guides for counts.
    ax.legend()  # Explain the mean reference line.
    save_figure(fig, path)  # Save the completed figure.


def write_boxplot(path, title, y_label, values, color):  # Summarize spread and outliers in one compact plot.
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)  # Create a square canvas for the summary plot.
    box = ax.boxplot(values, patch_artist=True, tick_labels=[y_label])  # Draw the quartile box and whiskers.
    box["boxes"][0].set(facecolor=color, alpha=0.6)  # Fill the box with the metric color.
    for median in box["medians"]:  # Highlight the median line.
        median.set(color="#111827", linewidth=2)  # Keep the median easy to see.
    ax.set_title(title)  # Show which angle and metric the graph represents.
    ax.set_ylabel(y_label)  # Label the metric on the vertical axis.
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.6)  # Add horizontal guides for easier reading.
    save_figure(fig, path)  # Save the completed figure.


def write_correlation_graph(path, title, results):  # Show the direct relationship between xmax and v0.
    xmax_values = [row[1] for row in results]  # Extract all range measurements.
    v0_values = [row[2] for row in results]  # Extract all launch-speed measurements.
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)  # Create a compact canvas for the correlation plot.
    ax.scatter(xmax_values, v0_values, color="#7c3aed", s=38)  # Plot each trial as one point in metric space.
    ax.set_title(title)  # Show which angle this correlation belongs to.
    ax.set_xlabel("xmax (m)")  # Put the range on the horizontal axis.
    ax.set_ylabel("v0 (m/s)")  # Put the derived speed on the vertical axis.
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)  # Add a light grid for easier reading.
    save_figure(fig, path)  # Save the completed figure.


def write_metric_graphs(target_dir, title_prefix, metric_name, y_label, labels, values, indices, color):  # Generate the standard plot set for one metric.
    base_title = f"{title_prefix}: {metric_name}"  # Reuse a consistent title prefix across graph types.
    write_line_graph(target_dir / f"{metric_name}_line.png", f"{base_title} line graph", y_label, labels, values, indices, color)  # Save the ordered line plot.
    write_scatter_graph(target_dir / f"{metric_name}_scatter.png", f"{base_title} scatter graph", y_label, labels, values, indices, color)  # Save the ordered scatter plot.
    write_bar_graph(target_dir / f"{metric_name}_bar.png", f"{base_title} bar graph", y_label, labels, values, color)  # Save the per-trial bar chart.
    write_histogram(target_dir / f"{metric_name}_histogram.png", f"{base_title} histogram", y_label, values, color)  # Save the distribution histogram.
    write_boxplot(target_dir / f"{metric_name}_boxplot.png", f"{base_title} boxplot", y_label, values, color)  # Save the spread summary plot.


def best_shot(results, angle_dir):  # Choose the most successful shot based on the largest xmax.
    best_name, best_xmax, best_v0, best_angle = max(results, key=lambda row: row[1])  # Select the result with the maximum horizontal range.
    best_path = angle_dir / f"{best_name}.txt"  # Map the winning result back to its source data file.
    return best_name, best_xmax, best_v0, best_angle, load_rows(best_path)  # Return the summary and the raw rows for plotting.


def write_best_shot_summary(path, best_name, best_xmax, best_v0, best_angle):  # Save which shot was chosen and why.
    lines = [  # Keep the selection rule explicit in the output file.
        f"selected_shot={best_name}",
        "selection_rule=largest_xmax",
        f"xmax_m={best_xmax:.6f}",
        f"v0_m_per_s={best_v0:.6f}",
        f"actual_angle_deg={best_angle:.6f}",
    ]
    path.write_text("\n".join(lines) + "\n")  # Write the summary text file.


def write_best_shot_x_graph(path, angle_deg, shot_name, rows):  # Plot x as a function of time for the selected shot.
    time_values = [row[0] for row in rows]  # Use the first column as time.
    x0 = rows[0][1]  # Use the first detected x-position as the launch reference.
    x_values = [abs(row[1] - x0) for row in rows]  # Convert signed coordinates into positive horizontal displacement.
    slope, intercept, fitted = linear_fit(time_values, x_values)  # Fit the expected linear horizontal motion.
    score = r_squared(x_values, fitted)  # Quantify how well the line matches the measured data.
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)  # Create a compact figure similar to the reference example.
    ax.scatter(time_values, x_values, color="#0f766e", s=18)  # Plot the measured points.
    ax.plot(time_values, fitted, color="#0f766e", linewidth=2)  # Overlay the best-fit linear model.
    ax.set_title(f"Angle {angle_deg} deg: {shot_name} horizontal displacement")  # Identify the shot and axis relation.
    ax.set_xlabel("t (s)")  # Label the time axis.
    ax.set_ylabel("x - x0 (m)")  # Label the horizontal displacement axis.
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)  # Add a light research-style grid.
    equation = f"x - x0 = {slope:.4f}t + {intercept:.4f}\nR^2 = {score:.4f}"  # Format the fit summary for the plot.
    ax.text(0.08, 0.82, equation, transform=ax.transAxes, fontsize=10, va="top")  # Place the fit annotation in the plotting area.
    save_figure(fig, path)  # Save the completed figure.


def write_best_shot_y_graph(path, angle_deg, shot_name, rows):  # Plot y as a function of time for the selected shot.
    time_values = [row[0] for row in rows]  # Use the first column as time.
    y_values = [row[2] for row in rows]  # Use the third column as vertical position.
    a, b, c, fitted = quadratic_fit(time_values, y_values)  # Fit the expected quadratic vertical motion.
    score = r_squared(y_values, fitted)  # Quantify how well the parabola matches the measured data.
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)  # Create a compact figure similar to the reference example.
    ax.scatter(time_values, y_values, color="#0f766e", s=18)  # Plot the measured points.
    ax.plot(time_values, fitted, color="#0f766e", linewidth=2)  # Overlay the best-fit quadratic model.
    ax.set_title(f"Angle {angle_deg} deg: {shot_name} y(t)")  # Identify the shot and axis relation.
    ax.set_xlabel("t (s)")  # Label the time axis.
    ax.set_ylabel("y (m)")  # Label the vertical position axis.
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)  # Add a light research-style grid.
    equation = f"y = {a:.4f}t^2 + {b:.4f}t + {c:.4f}\nR^2 = {score:.4f}"  # Format the fit summary for the plot.
    ax.text(0.08, 0.82, equation, transform=ax.transAxes, fontsize=10, va="top")  # Place the fit annotation in the plotting area.
    save_figure(fig, path)  # Save the completed figure.


def angle_directories(root):  # Find subfolders whose names are numeric angles.
    dirs = []  # Collect all valid angle folders.
    for path in sorted(root.iterdir(), key=lambda item: int(item.name) if item.is_dir() and item.name.isdigit() else item.name):
        if path.is_dir() and path.name.isdigit():  # Only keep folders like 30 or 60.
            dirs.append((path, int(path.name)))  # Store both the path and numeric angle.
    return dirs  # Return the discovered angle folders.


def height_directories(root):  # Find subfolders whose names are numeric heights in centimeters.
    dirs = []  # Collect all valid height folders.
    for path in sorted(root.iterdir(), key=lambda item: float(item.name) if item.is_dir() else item.name):
        try:
            height_cm = float(path.name) if path.is_dir() else None  # Parse folder names like 10 or 12.5 as centimeters.
        except ValueError:
            continue
        if path.is_dir() and height_cm is not None:
            dirs.append((path, height_cm))  # Store both the path and numeric height in centimeters.
    return dirs  # Return the discovered height folders.


def write_best_shot_x_graph_with_title(path, title_prefix, shot_name, rows):  # Plot x as a function of time for the selected shot.
    time_values = [row[0] for row in rows]  # Use the first column as time.
    x0 = rows[0][1]  # Use the first detected x-position as the launch reference.
    x_values = [abs(row[1] - x0) for row in rows]  # Convert signed coordinates into positive horizontal displacement.
    slope, intercept, fitted = linear_fit(time_values, x_values)  # Fit the expected linear horizontal motion.
    score = r_squared(x_values, fitted)  # Quantify how well the line matches the measured data.
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)  # Create a compact figure similar to the reference example.
    ax.scatter(time_values, x_values, color="#0f766e", s=18)  # Plot the measured points.
    ax.plot(time_values, fitted, color="#0f766e", linewidth=2)  # Overlay the best-fit linear model.
    ax.set_title(f"{title_prefix}: {shot_name} horizontal displacement")  # Identify the shot and axis relation.
    ax.set_xlabel("t (s)")  # Label the time axis.
    ax.set_ylabel("x - x0 (m)")  # Label the horizontal displacement axis.
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)  # Add a light research-style grid.
    equation = f"x - x0 = {slope:.4f}t + {intercept:.4f}\nR^2 = {score:.4f}"  # Format the fit summary for the plot.
    ax.text(0.08, 0.82, equation, transform=ax.transAxes, fontsize=10, va="top")  # Place the fit annotation in the plotting area.
    save_figure(fig, path)  # Save the completed figure.


def write_best_shot_y_graph_with_title(path, title_prefix, shot_name, rows):  # Plot y as a function of time for the selected shot.
    time_values = [row[0] for row in rows]  # Use the first column as time.
    y_values = [row[2] for row in rows]  # Use the third column as vertical position.
    a, b, c, fitted = quadratic_fit(time_values, y_values)  # Fit the expected quadratic vertical motion.
    score = r_squared(y_values, fitted)  # Quantify how well the parabola matches the measured data.
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)  # Create a compact figure similar to the reference example.
    ax.scatter(time_values, y_values, color="#0f766e", s=18)  # Plot the measured points.
    ax.plot(time_values, fitted, color="#0f766e", linewidth=2)  # Overlay the best-fit quadratic model.
    ax.set_title(f"{title_prefix}: {shot_name} y(t)")  # Identify the shot and axis relation.
    ax.set_xlabel("t (s)")  # Label the time axis.
    ax.set_ylabel("y (m)")  # Label the vertical position axis.
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)  # Add a light research-style grid.
    equation = f"y = {a:.4f}t^2 + {b:.4f}t + {c:.4f}\nR^2 = {score:.4f}"  # Format the fit summary for the plot.
    ax.text(0.08, 0.82, equation, transform=ax.transAxes, fontsize=10, va="top")  # Place the fit annotation in the plotting area.
    save_figure(fig, path)  # Save the completed figure.


def choose_mode():  # Ask the user which input layout to process.
    while True:  # Keep prompting until the user enters a supported mode.
        mode = input("Choose mode ('an' for angle, 'he' for height): ").strip().lower()
        if mode in {"an", "he"}:
            return mode
        print("Please enter 'an' or 'he'.")


def process_angle_mode():  # Run the original processing pipeline for angle folders.
    data_root = Path("an")  # Root folder containing angle-named subfolders.
    processed = 0  # Count how many angle folders produced outputs.
    for angle_dir, angle_deg in angle_directories(data_root):  # Walk through all numeric angle folders.
        results = compute_angle_results(angle_dir, angle_deg)  # Calculate the metrics for this angle.
        if not results:  # Skip empty folders or folders with unusable files.
            continue
        target_dir = OUTPUT_ROOT / angle_dir.name  # Mirror the input folder name in the output tree.
        target_dir.mkdir(parents=True, exist_ok=True)  # Ensure the per-angle output folder exists.
        write_csv(target_dir / f"{angle_dir.name}_results.csv", results)  # Save the per-file table.
        write_stats(target_dir / "stats.txt", results)  # Save the standard-deviation summary.
        xmax_labels, xmax_values, xmax_indices = metric_series(results, 1)  # Prepare the xmax series for plotting.
        v0_labels, v0_values, v0_indices = metric_series(results, 2)  # Prepare the v0 series for plotting.
        write_metric_graphs(target_dir, f"Angle {angle_deg} deg", "xmax", "xmax (m)", xmax_labels, xmax_values, xmax_indices, "#1d4ed8")  # Generate the xmax graph set.
        write_metric_graphs(target_dir, f"Angle {angle_deg} deg", "v0", "v0 (m/s)", v0_labels, v0_values, v0_indices, "#dc2626")  # Generate the v0 graph set.
        write_correlation_graph(target_dir / "xmax_vs_v0_scatter.png", f"Angle {angle_deg} deg: xmax vs v0", results)  # Generate the metric relationship plot.
        best_name, best_xmax, best_v0, best_angle, best_rows = best_shot(results, angle_dir)  # Select the shot with the largest measured range.
        write_best_shot_summary(target_dir / "best_shot.txt", best_name, best_xmax, best_v0, best_angle)  # Save the selected-shot metadata.
        write_best_shot_x_graph_with_title(target_dir / "best_shot_x_vs_t.png", f"Angle {angle_deg} deg", best_name, best_rows)  # Generate the horizontal-position graph.
        write_best_shot_y_graph_with_title(target_dir / "best_shot_y_vs_t.png", f"Angle {angle_deg} deg", best_name, best_rows)  # Generate the vertical-position graph.
        processed += 1  # Count the completed angle folder.
        print(f"saved outputs for angle {angle_deg} to {target_dir}")  # Report progress in the terminal.
    print(f"processed {processed} angle folder(s)")  # Show the final processing count.


def process_height_mode():  # Run the processing pipeline for height folders.
    data_root = Path("he")  # Root folder containing height-named subfolders.
    target_root = OUTPUT_ROOT / "he"  # Keep height-mode outputs under a dedicated subtree.
    processed = 0  # Count how many height folders produced outputs.
    for height_dir, height_cm in height_directories(data_root):  # Walk through all numeric height folders.
        results = compute_height_results(height_dir, height_cm)  # Calculate the metrics for this height.
        if not results:  # Skip empty folders or folders with unusable files.
            continue
        target_dir = target_root / height_dir.name  # Mirror the input folder name in the output tree.
        target_dir.mkdir(parents=True, exist_ok=True)  # Ensure the per-height output folder exists.
        write_csv(target_dir / f"{height_dir.name}_results.csv", results)  # Save the per-file table.
        write_stats(target_dir / "stats.txt", results)  # Save the standard-deviation summary.
        xmax_labels, xmax_values, xmax_indices = metric_series(results, 1)  # Prepare the xmax series for plotting.
        v0_labels, v0_values, v0_indices = metric_series(results, 2)  # Prepare the v0 series for plotting.
        title_prefix = f"Height {height_cm:g} cm"
        write_metric_graphs(target_dir, title_prefix, "xmax", "xmax (m)", xmax_labels, xmax_values, xmax_indices, "#1d4ed8")  # Generate the xmax graph set.
        write_metric_graphs(target_dir, title_prefix, "v0", "v0 (m/s)", v0_labels, v0_values, v0_indices, "#dc2626")  # Generate the v0 graph set.
        write_correlation_graph(target_dir / "xmax_vs_v0_scatter.png", f"{title_prefix}: xmax vs v0", results)  # Generate the metric relationship plot.
        best_name, best_xmax, best_v0, best_angle, best_rows = best_shot(results, height_dir)  # Select the shot with the largest measured range.
        write_best_shot_summary(target_dir / "best_shot.txt", best_name, best_xmax, best_v0, best_angle)  # Save the selected-shot metadata.
        write_best_shot_x_graph_with_title(target_dir / "best_shot_x_vs_t.png", title_prefix, best_name, best_rows)  # Generate the horizontal-position graph.
        write_best_shot_y_graph_with_title(target_dir / "best_shot_y_vs_t.png", title_prefix, best_name, best_rows)  # Generate the vertical-position graph.
        processed += 1  # Count the completed height folder.
        print(f"saved outputs for height {height_cm:g} cm to {target_dir}")  # Report progress in the terminal.
    print(f"processed {processed} height folder(s)")  # Show the final processing count.


def main():  # Run the full processing pipeline for every angle folder.
    OUTPUT_ROOT.mkdir(exist_ok=True)  # Ensure the root output folder exists.
    mode = choose_mode()  # Ask which input layout to process this run.
    if mode == "an":  # Preserve the original angle-driven workflow.
        process_angle_mode()
    else:  # Run the new height-driven workflow.
        process_height_mode()


if __name__ == "__main__":  # Run the script only when executed directly.
    main()
