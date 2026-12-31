"""
G14 MLP - Main Execution Pipeline
Part 2
"""

import subprocess
import sys


STEPS = [
    ("Training and Hyperparameter Optimization", "scripts.run_training"),
    ("Robustness Analysis", "src.robustness"),
    ("Ablation Study", "scripts.run_ablation"),
    ("Explainability & Stability (Part 3)", "scripts.run_explicability"),
    ("Final Test Evaluation", "scripts.run_evaluation"),
    ("Statistical Testing & Optimism Gaps (Part 3)", "scripts.run_statistical_tests"),
]


def main():
    print("=" * 60)
    print("G14 MLP - PART 2 EXECUTION")
    print("=" * 60)

    for name, module in STEPS:
        print(f"\nStarting: {name}")

        subprocess.run(
            [sys.executable, "-m", module],
            check=True
        )

        print(f"Completed: {name}")

    print("\nAll Part 2 steps completed successfully.")


if __name__ == "__main__":
    main()