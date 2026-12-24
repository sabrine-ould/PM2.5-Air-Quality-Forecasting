
"""
G14 MLP - Run Final Test Evaluation
"""

from src.test_evaluation import evaluate_final_test


def main():
    print("=" * 50)
    print("G14 MLP - FINAL TEST EVALUATION")
    print("=" * 50)

    evaluate_final_test()

    print("\nFinal test evaluation completed.")


if __name__ == "__main__":
    main()
