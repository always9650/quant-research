import os
import re
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend

def find_latest_run_dir(log_dir="./runs/train"):
    """Find the latest training run directory."""
    dirs = [d for d in os.listdir(log_dir) if os.path.isdir(os.path.join(log_dir, d))]
    if not dirs:
        raise FileNotFoundError(f"No training run directories found in {log_dir}")

    # Extract numbers from directory names and find the max
    dir_nums = []
    for d in dirs:
        match = re.search(r'_(\d+)$', d)
        if match:
            dir_nums.append(int(match.group(1)))

    if not dir_nums:
        # If no numbered directories, just take the most recently modified one
        latest_dir = max(dirs, key=lambda d: os.path.getmtime(os.path.join(log_dir, d)))
        return os.path.join(log_dir, latest_dir)

    latest_num = max(dir_nums)
    # Find the corresponding directory name
    for d in dirs:
        if d.endswith(f'_{latest_num}'):
            return os.path.join(log_dir, d)

    # Fallback if naming scheme is inconsistent
    latest_dir = max(dirs, key=lambda d: os.path.getmtime(os.path.join(log_dir, d)))
    return os.path.join(log_dir, latest_dir)


def plot_tensorboard_scalars(log_dir):
    """
    Reads TensorBoard event files from the latest run directory,
    plots specified scalars, and saves the plot as a PNG file.
    """
    # Extract the base name of the run directory for the output filename
    run_name = os.path.basename(log_dir)
    
    # Define the plot directory and create it if it doesn't exist
    plot_dir = os.path.join("runs", "plot")
    os.makedirs(plot_dir, exist_ok=True)
    
    # Construct the full output path
    output_path = os.path.join(plot_dir, f"{run_name}.png")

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

    # The tags to plot
    tags_to_plot = [
        'rollout/ep_len_mean', 'rollout/ep_rew_mean', 'train/approx_kl',
        'train/clip_fraction', 'train/clip_range', 'train/entropy_loss',
        'train/explained_variance', 'train/learning_rate', 'train/loss',
        'train/policy_gradient_loss', 'train/value_loss'
    ]

    # Filter available tags
    available_tags = event_acc.Tags()['scalars']
    plot_tags = [tag for tag in tags_to_plot if tag in available_tags]

    if not plot_tags:
        print("None of the specified tags were found in the event file.")
        return

    # Create subplots
    num_tags = len(plot_tags)
    num_cols = 3
    num_rows = (num_tags + num_cols - 1) // num_cols
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, num_rows * 4))
    axes = axes.flatten()  # Flatten to 1D array for easy iteration

    for i, tag in enumerate(plot_tags):
        try:
            scalars = event_acc.Scalars(tag)
            steps = [s.step for s in scalars]
            values = [s.value for s in scalars]

            ax = axes[i]
            ax.plot(steps, values)
            ax.set_title(tag.replace('_', ' ').title())
            ax.set_xlabel("Step")
            ax.set_ylabel("Value")
            ax.grid(True)
        except KeyError:
            print(f"Tag '{tag}' not found in event file.")
            axes[i].set_title(f"'{tag}' not found")
            axes[i].axis('off')


    # Hide unused subplots
    for i in range(num_tags, len(axes)):
        axes[i].axis('off')

    plt.tight_layout(pad=3.0)
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    try:
        latest_run_dir = find_latest_run_dir()
        print(f"Found latest run directory: {latest_run_dir}")
        plot_tensorboard_scalars(latest_run_dir)
    except FileNotFoundError as e:
        print(f"Error: {e}")
