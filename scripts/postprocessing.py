import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

def evaluate_dataset(dataset_name, n_splits=10):

    results = []

    for i in range(1, n_splits + 1):

        test_path = f"data/processed/test/{dataset_name}_test_{i}.csv"
        result_path = f"results/{dataset_name}_{i}.csv"

        df_test = pd.read_csv(test_path, header=None)
        df_pred = pd.read_csv(result_path, header=None)

        y_true = df_test.iloc[:, -1]
        y_pred = df_pred.iloc[:, 0]

        results.append({
            "fold": i,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1_score": f1_score(y_true, y_pred, zero_division=0)
        })

    return pd.DataFrame(results)


def summarize_results(results):

    metrics = results.drop(columns=["fold"])

    summary = pd.DataFrame({
        "mean": metrics.mean(),
        "std": metrics.std()
    })

    return summary


def accumulated_confusion_matrix(dataset_name, n_splits=10):

    matrix = np.zeros((2, 2), dtype=int)

    for i in range(1, n_splits + 1):

        test_path = f"data/processed/test/{dataset_name}_test_{i}.csv"
        result_path = f"results/{dataset_name}_{i}.csv"

        y_true = pd.read_csv(test_path, header=None).iloc[:, -1]
        y_pred = pd.read_csv(result_path, header=None).iloc[:, 0]

        matrix += confusion_matrix(y_true, y_pred, labels=[0, 1])

    return matrix


def plot_training_history(dataset_name, n_splits=10):

    plt.figure(figsize=(10, 5))

    for i in range(1, n_splits + 1):

        history_path = f"results/history/{dataset_name}_{i}.csv"

        df = pd.read_csv(history_path)

        plt.plot(
            df["epoch"],
            df["error_rate"] * 100,
            label=f"Fold {i}",
            alpha=0.7
        )

    plt.xlabel("Epoch")
    plt.ylabel("Training error (%)")
    plt.title(f"Training convergence - {dataset_name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.show()

def plot_mean_training_history(dataset_name, n_splits=10):

    histories = []

    for i in range(1, n_splits + 1):

        path = f"results/history/{dataset_name}_{i}.csv"

        df = pd.read_csv(path)

        histories.append(
            df.set_index("epoch")["error_rate"]
        )

    history = pd.concat(histories, axis=1)

    history = history.ffill()

    mean = history.mean(axis=1) * 100
    std = history.std(axis=1) * 100

    plt.figure(figsize=(10, 5))

    plt.plot(mean.index, mean, label="Mean training error")

    plt.fill_between(
        mean.index,
        (mean - std).clip(lower=0),
        mean + std,
        alpha=0.2,
        label="Standard deviation"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Training error (%)")
    plt.title(f"Mean training convergence - {dataset_name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    iris_results = evaluate_dataset("iris")
    banknote_results = evaluate_dataset("banknote")
    sintetic_results = evaluate_dataset("sintetic")
    banknote_4d_results = evaluate_dataset("banknote_4d")

    print("\nIris:")
    print(iris_results)

    print("\nBanknote:")
    print(banknote_results)

    print("\nSintetic:")
    print(sintetic_results)

    print("\nBanknote 4D:")
    print(banknote_4d_results)

    print("\nIris summary:")
    print(summarize_results(iris_results))

    print("\nBanknote summary:")
    print(summarize_results(banknote_results))

    print("\nSintetic summary:")
    print(summarize_results(sintetic_results))

    print("\nBanknote 4D summary:")
    print(summarize_results(banknote_4d_results))

    print("\nIris confusion matrix:")
    print(accumulated_confusion_matrix("iris"))

    print("\nBanknote confusion matrix:")
    print(accumulated_confusion_matrix("banknote"))

    print("\nSintetic confusion matrix:")
    print(accumulated_confusion_matrix("sintetic"))

    print("\nBanknote 4D confusion matrix:")
    print(accumulated_confusion_matrix("banknote_4d"))

    plot_training_history("iris")
    plot_training_history("banknote")
    plot_training_history("sintetic")
    plot_training_history("banknote_4d")

    plot_mean_training_history("iris")
    plot_mean_training_history("banknote")
    plot_mean_training_history("sintetic")
    plot_mean_training_history("banknote_4d")
