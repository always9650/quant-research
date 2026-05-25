import argparse
import os
import re
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend


def find_latest_project_dir(runs_root: str = "./runs") -> str:
    """Find the most recently modified project directory under runs_root."""
    dirs = [d for d in os.listdir(runs_root) if os.path.isdir(os.path.join(runs_root, d))]
    if not dirs:
        raise FileNotFoundError(f"No directories found in {runs_root}")
    return os.path.join(runs_root, max(dirs, key=lambda d: os.path.getmtime(os.path.join(runs_root, d))))


def find_tfevents_subdir(project_dir: str) -> str:
    """Find the subdirectory inside project_dir that contains a tfevents file.

    If tfevents is directly in project_dir, return project_dir (backward compat).
    Otherwise, search one level of subdirectories and return the latest one with tfevents.
    """
    if any("events.out.tfevents" in f for f in os.listdir(project_dir)):
        return project_dir

    subdirs = sorted(
        [d for d in os.listdir(project_dir) if os.path.isdir(os.path.join(project_dir, d))],
        key=lambda d: os.path.getmtime(os.path.join(project_dir, d)),
        reverse=True,
    )
    for subdir in subdirs:
        subdir_path = os.path.join(project_dir, subdir)
        if any("events.out.tfevents" in f for f in os.listdir(subdir_path)):
            return subdir_path

    raise FileNotFoundError(f"No tfevents file found in {project_dir} or its subdirectories")


def plot_tensorboard_scalars(run_dir: str) -> None:
    """
    Reads TensorBoard event files from run_dir (project directory),
    plots specified scalars, and saves the plot as a PNG file.

    Output path: plots/{project_name}/{run_folder_name}.png
    Example: plots/btcusdt_1min_001/PPO_Training_1.png
    """
    project_name = os.path.basename(run_dir.rstrip("/"))
    log_dir = find_tfevents_subdir(run_dir)
    run_folder_name = os.path.basename(log_dir)

    plot_dir = os.path.join("plots", project_name)
    os.makedirs(plot_dir, exist_ok=True)
    output_path = os.path.join(plot_dir, f"{run_folder_name}.png")

    # Find the tfevents file
    try:
        event_file = [f for f in os.listdir(log_dir) if "events.out.tfevents" in f][0]
        event_path = os.path.join(log_dir, event_file)
    except IndexError:
        print(f"No tfevents file found in {log_dir}")
        return

    # Initialize EventAccumulator
    event_acc = EventAccumulator(event_path, size_guidance={'scalars': 0})
    event_acc.Reload()

    available_tags = event_acc.Tags()['scalars']

    # Section 1: rollout/train tags
    tags_to_plot = [
        'rollout/ep_len_mean', 'rollout/ep_rew_mean', 'train/approx_kl',
        'train/clip_fraction', 'train/clip_range', 'train/entropy_loss',
        'train/explained_variance', 'train/learning_rate', 'train/loss',
        'train/policy_gradient_loss', 'train/value_loss'
    ]
    plot_tags = [tag for tag in tags_to_plot if tag in available_tags]

    # Section 2: eval_on_valid_set metrics (each shown as _mean + _std band)
    eval_metrics = [
        "CAGR",
        "Calmar Ratio",
        "Max Drawdown",
        "Ulcer Index",
        "Sharpe Ratio",
        "Sortino Ratio",
        "Win Rate",
        "Total Trades",
        "total_assets",
        # L-D12 direction-prediction diagnostics
        "Directional Accuracy h5",
        "Directional Accuracy h30",
        "Reward-Return Corr h5",
        "Reward-Return Corr h30",
        "Safety Override Rate",
        "ActCondRet h5 Buy",
        "ActCondRet h5 Sell",
        "ActCondRet h5 Hold",
    ]

    if not plot_tags and not eval_metrics:
        print("None of the specified tags were found in the event file.")
        return

    num_cols = 3
    section1_rows = (len(plot_tags) + num_cols - 1) // num_cols if plot_tags else 0
    section2_rows = (len(eval_metrics) + num_cols - 1) // num_cols
    total_rows = section1_rows + section2_rows

    fig, axes = plt.subplots(total_rows, num_cols, figsize=(15, total_rows * 4))
    axes = axes.flatten()

    # --- Section 1: rollout/train ---
    for i, tag in enumerate(plot_tags):
        ax = axes[i]
        try:
            scalars = event_acc.Scalars(tag)
            steps = [s.step for s in scalars]
            values = [s.value for s in scalars]
            ax.plot(steps, values)
            ax.set_title(tag.replace('_', ' ').title())
            ax.set_xlabel("Step")
            ax.set_ylabel("Value")
            ax.grid(True)
        except KeyError:
            print(f"Tag '{tag}' not found in event file.")
            ax.set_title(f"'{tag}' not found")
            ax.axis('off')

    # Hide unused slots in section 1
    for i in range(len(plot_tags), section1_rows * num_cols):
        axes[i].axis('off')

    # --- Section 2: eval_on_valid_set (mean line + std band) ---
    section2_start = section1_rows * num_cols
    import numpy as _np
    for j, metric in enumerate(eval_metrics):
        ax = axes[section2_start + j]
        tag_mean = f"eval_on_valid_set/{metric}_mean"
        tag_std = f"eval_on_valid_set/{metric}_std"
        has_data = False

        if tag_mean in available_tags:
            mean_scalars = event_acc.Scalars(tag_mean)
            steps = _np.array([s.step for s in mean_scalars])
            means = _np.array([s.value for s in mean_scalars])
            ax.plot(steps, means, color='tab:orange', label='mean')
            if tag_std in available_tags:
                std_scalars = event_acc.Scalars(tag_std)
                # align by step (assume same cadence)
                stds = _np.array([s.value for s in std_scalars])
                if len(stds) == len(means):
                    ax.fill_between(steps, means - stds, means + stds,
                                    alpha=0.2, color='tab:orange', label='±1σ')
            has_data = True

        if has_data:
            ax.set_title(f"eval / {metric}")
            ax.set_xlabel("Step")
            ax.set_ylabel("Value")
            ax.grid(True)
            ax.legend()
        else:
            print(f"Eval metric '{metric}' not found in event file.")
            ax.set_title(f"eval / {metric}\n(not found)")
            ax.axis('off')

    # Hide unused slots in section 2
    for j in range(len(eval_metrics), section2_rows * num_cols):
        axes[section2_start + j].axis('off')

    plt.tight_layout(pad=3.0)
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot TensorBoard scalars from a training run.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Output: plots/{project_name}/{run_folder_name}.png",
    )
    parser.add_argument(
        "--run-dir", type=str, default=None,
        help="Path to the project run directory (e.g. runs/btcusdt_1min_001). "
             "If omitted, auto-detects the most recently modified directory under ./runs/.",
    )
    args = parser.parse_args()

    try:
        run_dir = args.run_dir if args.run_dir else find_latest_project_dir()
        print(f"Using run directory: {run_dir}")
        plot_tensorboard_scalars(run_dir)
    except FileNotFoundError as e:
        print(f"Error: {e}")
