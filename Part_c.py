import os
import zipfile
import urllib.request
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


folder = "outputs"

if not os.path.exists(folder):
    os.makedirs(folder)


def make_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def bank_marketing_part():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip"
    zip_path = os.path.join(folder, "bank.zip")

    urllib.request.urlretrieve(url, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zip_file:
        zip_file.extract("bank-full.csv", folder)

    file_path = os.path.join(folder, "bank-full.csv")

    data = pd.read_csv(file_path, sep=";")

    x = data.drop("y", axis=1)
    y = data["y"]

    categorical_features = x.select_dtypes(include=["object"]).columns
    numeric_features = x.select_dtypes(exclude=["object"]).columns

    # Holdout method: 80% training, 20% testing
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Preprocessing:
    # StandardScaler for numeric features
    # OneHotEncoder for categorical features
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", make_one_hot_encoder(), categorical_features)
        ]
    )

    x_train_processed = preprocessor.fit_transform(x_train)
    x_test_processed = preprocessor.transform(x_test)

    # Neural Network classifier
    model = MLPClassifier(
        hidden_layer_sizes=(50, 30),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=42,
        early_stopping=True
    )

    # Train classifier
    model.fit(x_train_processed, y_train)

    # Test classifier
    predictions = model.predict(x_test_processed)

    # Evaluation
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=["no", "yes"])
    report = classification_report(y_test, predictions, zero_division=0)

    # Save confusion matrix image
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["no", "yes"]
    )

    display.plot()
    plt.title("Bank Marketing Dataset - Neural Network Confusion Matrix")
    plt.savefig(
        os.path.join(folder, "bank_marketing_neural_network_confusion_matrix.png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    return data, x_train, x_test, y_test, predictions, accuracy, matrix, report, numeric_features, categorical_features


def main():
    data, x_train, x_test, y_test, predictions, accuracy, matrix, report, numeric_features, categorical_features = bank_marketing_part()

    print("PART C - CLASSIFICATION ON A UCI DATASET")
    print("----------------------------------------")

    print("\n1. DATASET DESCRIPTION")
    print("----------------------")
    print("Dataset Name: Bank Marketing")
    print("Source: UCI Machine Learning Repository")
    print("Task Type: Classification")
    print("Number of instances:", len(data))
    print("Number of features:", len(data.columns) - 1)

    print("\nNumeric Features:")
    for feature in numeric_features:
        print("-", feature)

    print("\nCategorical Features:")
    for feature in categorical_features:
        print("-", feature)

    print("\nTarget variable: y")
    print("Target values:", sorted(data["y"].unique()))
    print("Target meaning: whether the client subscribed to a term deposit")

    print("\n2. TRAINING AND TESTING SPLIT")
    print("-----------------------------")
    print("Evaluation method: Holdout")
    print("Training percentage: 80%")
    print("Testing percentage: 20%")
    print("Training instances:", len(x_train))
    print("Testing instances:", len(x_test))

    print("\n3. CLASSIFIER TRAINING AND TESTING")
    print("----------------------------------")
    print("Classifier used: Neural Network")
    print("Model: MLPClassifier")
    print("Hidden layers: 50 neurons, then 30 neurons")
    print("Activation function: ReLU")
    print("Solver: Adam")
    print("Preprocessing: StandardScaler for numeric features and OneHotEncoder for categorical features")
    print("The classifier was trained on the training set and tested on the unseen testing set.")

    print("\n4. EVALUATION METRICS")
    print("---------------------")

    correct = sum(y_test.values == predictions)
    total = len(y_test)
    wrong = total - correct

    print("Correct predictions:", str(correct) + " / " + str(total))
    print("Wrong predictions:", str(wrong) + " / " + str(total))
    print("Accuracy:", str(correct) + "/" + str(total), "=", round(accuracy, 4), "=", str(round(accuracy * 100, 2)) + "%")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(report)

    print("\nOutput image saved as:")
    print("outputs/bank_marketing_neural_network_confusion_matrix.png")


if __name__ == "__main__":
    main()