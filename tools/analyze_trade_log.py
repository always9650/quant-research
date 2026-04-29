"""Trade log anomaly analyzer for debug research.

Replaces the ad-hoc awk commands in debug_program.md Step 4-A.
Outputs a JSON anomaly summary and the first 50 rows of the log.

Trade log column order (1-indexed):
  1=Date, 2=Portfolio_Value, 3=step, 4=predict_action, 5=reward,
  6=action_type, 7=trade_success, 8=trade_amount, 9=current_cash,
  10=current_position, 11=current_price
"""

import argparse
import csv
import glob
import json
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path


HOLD_IDX = 2
REWARD_OUTLIER_THRESHOLD = 10.0
FLOAT_NOISE_THRESHOLD = 1e-10


@dataclass
class AnomalyCounts:
    total_steps: int = 0
    defense_triggered: int = 0     # predict_action != action_type
    reward_outliers: int = 0       # |reward| > 10
    float_noise: int = 0           # reward != 0 but |reward| < 1e-10
    trade_inconsistency: int = 0   # trade_success=True && trade_amount=0
    hold_no_pos_positive_reward: int = 0  # Hold + no position + reward > 0


def resolve_log_path(log_file: str) -> Path:
    if "*" in log_file or "?" in log_file:
        matches = sorted(glob.glob(log_file))
        if not matches:
            raise FileNotFoundError(f"No files matched: {log_file}")
        return Path(matches[-1])
    path = Path(log_file)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {log_file}")
    return path


def analyze(log_path: Path) -> tuple[AnomalyCounts, list[dict]]:
    counts = AnomalyCounts()
    preview_rows: list[dict] = []

    with log_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            counts.total_steps += 1

            predict = int(row["predict_action"])
            action = int(row["action_type"])
            reward = float(row["reward"])
            trade_success = row["trade_success"].strip().lower() == "true"
            trade_amount = float(row["trade_amount"])
            position = float(row["current_position"])

            if predict != action:
                counts.defense_triggered += 1

            if abs(reward) > REWARD_OUTLIER_THRESHOLD:
                counts.reward_outliers += 1

            if reward != 0.0 and abs(reward) < FLOAT_NOISE_THRESHOLD:
                counts.float_noise += 1

            if trade_success and trade_amount == 0.0:
                counts.trade_inconsistency += 1

            if action == HOLD_IDX and position == 0.0 and reward > 0.0:
                counts.hold_no_pos_positive_reward += 1

            if i < 50:
                preview_rows.append(row)

    return counts, preview_rows


def print_preview(rows: list[dict]) -> None:
    if not rows:
        return
    headers = list(rows[0].keys())
    col_widths = {h: max(len(h), max(len(r.get(h, "")) for r in rows)) for h in headers}

    header_line = " | ".join(h.ljust(col_widths[h]) for h in headers)
    print(header_line)
    print("-" * len(header_line))
    for row in rows:
        print(" | ".join(row.get(h, "").ljust(col_widths[h]) for h in headers))


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze trade log for debug anomalies")
    parser.add_argument("--log-file", required=True, help="Path to trade_log_*.csv (glob supported)")
    parser.add_argument("--json-only", action="store_true", help="Print JSON only, no preview table")
    args = parser.parse_args()

    try:
        log_path = resolve_log_path(args.log_file)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Analyzing: {log_path}\n", file=sys.stderr)
    counts, preview_rows = analyze(log_path)

    print(json.dumps(asdict(counts), indent=2))

    if not args.json_only:
        print(f"\n--- First {len(preview_rows)} rows ---")
        print_preview(preview_rows)


if __name__ == "__main__":
    main()
