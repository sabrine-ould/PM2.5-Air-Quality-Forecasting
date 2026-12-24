
"""
G14 MLP - Run Training and Hyperparameter Optimization
Sections 6.1 - 6.5
"""

from src.tuning import run_tuning
from src.train import run_training


def main():

    print("=" * 60)
    print("G14 MLP - TRAINING PIPELINE")
    print("=" * 60)

    print("\n[1/2] HYPERPARAMETER OPTIMIZATION")
    run_tuning()

    print("\n[2/2] MLP CROSS-VALIDATION TRAINING")
    run_training()

    print("\nTraining pipeline completed.")


if __name__ == "__main__":
    main()
