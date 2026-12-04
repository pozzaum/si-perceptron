import numpy as np
import pandas as pd
import sklearn as sk
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold 


def generate_non_linear_ds():

    df = pd.read_csv("data/raw/data_banknote_authentication.txt", header=None, names=["variance", "skewness", "curtosis", "entropy", "class"])
    df_non_linear = df[["variance", "skewness", "class"]]
    df_non_linear.to_csv("data/processed/banknote_ds.csv", index=False, header=False)
    df_non_linear_extract = pd.read_csv("data/processed/banknote_ds.csv", header=None, names=["variance", "skewness", "class"])

    plt.scatter(
        df_non_linear["variance"],
        df_non_linear["skewness"],
        c=df_non_linear["class"],
        cmap="bwr",
        s=10
    )
    plt.xlabel("Variance")
    plt.ylabel("Skewness")
    plt.title("Banknote Authentication - 2D")
    plt.show()

    print(df)
    print(df_non_linear_extract)

    generate_folds(df_non_linear, "banknote")


def generate_multidimensional_ds():

    df = pd.read_csv(
        "data/raw/data_banknote_authentication.txt",
        header=None,
        names=["variance", "skewness", "curtosis", "entropy", "class"]
    )

    df.to_csv(
        "data/processed/banknote_4d_ds.csv",
        index=False,
        header=False
    )

    generate_folds(df, "banknote_4d")


def generate_linear_ds():

    df = pd.read_csv("data/raw/iris.data", header=None, names=["sepal_length", "sepal_width", "petal_length", "petal_width", "species"])

    df_linear = df[["petal_length", "petal_width", "species"]].copy()

    df_linear = df_linear[df_linear["species"].isin(
        ["Iris-setosa", "Iris-versicolor"]
    )]

    df_linear["species"] = df_linear["species"].map({
        "Iris-setosa": 0,
        "Iris-versicolor": 1
    })

    df_linear.to_csv("data/processed/iris_ds.csv", index=False, header=False)
    df_linear_extract = pd.read_csv("data/processed/iris_ds.csv", header=None, names=["petal_length", "petal_width", "species"])

    plt.scatter(
        df_linear["petal_length"],
        df_linear["petal_width"],
        c=df_linear["species"],
        cmap="bwr",
        s=10
    )
    plt.xlabel("Petal Length")
    plt.ylabel("Petal Width")
    plt.title("Iris - 2D")
    plt.show()

    print(df)
    print(df_linear_extract)

    generate_folds(df_linear, "iris")


def generate_sintetic_ds():

    np.random.seed(42)

    X = np.random.uniform(-10, 10, (200, 2))

    Y = (X[:, 0] + X[:, 1] >= 0).astype(int)

    df = pd.DataFrame(X, columns=["x1", "x2"])
    df["class"] = Y

    df.to_csv("data/processed/sintetic_ds.csv", index=False, header=False)

    generate_folds(df, "sintetic")


def generate_folds(df, dataset_name, n_splits=10):

    X = df.iloc[:, :-1]
    Y = df.iloc[:, -1]

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    for fold, (train_idx, test_idx) in enumerate(
        skf.split(X, Y), start=1
    ):
        df_train = df.iloc[train_idx]
        df_test = df.iloc[test_idx]

        df_train.to_csv(
            f"data/processed/train/{dataset_name}_train_{fold}.csv",
            index=False, header=False
        )

        df_test.to_csv(
            f"data/processed/test/{dataset_name}_test_{fold}.csv",
            index=False, header=False
        )

if __name__ == "__main__":
    generate_non_linear_ds()
    generate_multidimensional_ds()
    generate_linear_ds()
    generate_sintetic_ds()