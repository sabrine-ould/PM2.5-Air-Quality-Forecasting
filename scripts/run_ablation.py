
"""
G14 MLP - Run Ablation Study
"""

from src.ablation import run_ablation


def main():
    print("=" * 50)
    print("G14 MLP - ABLATION STUDY")
    print("=" * 50)

    run_ablation()

    print("\nAblation study completed.")


if __name__ == "__main__":
    main()
