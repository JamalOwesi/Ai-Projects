import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.naive_bayes import CategoricalNB
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay


folder = "outputs"

if not os.path.exists(folder):
    os.makedirs(folder)


def get_data():
    data = {
        "Outlook": [
            "Sunny", "Sunny", "Overcast", "Rain", "Rain", "Rain",
            "Overcast", "Sunny", "Sunny", "Rain", "Sunny",
            "Overcast", "Overcast", "Rain"
        ],
        "Temperature": [
            "Hot", "Hot", "Hot", "Mild", "Cool", "Cool",
            "Cool", "Mild", "Cool", "Mild", "Mild",
            "Mild", "Hot", "Mild"
        ],
        "Humidity": [
            "High", "High", "High", "High", "Normal", "Normal",
            "Normal", "High", "Normal", "Normal", "Normal",
            "High", "Normal", "High"
        ],
        "Wind": [
            "Weak", "Strong", "Weak", "Weak", "Weak", "Strong",
            "Strong", "Weak", "Weak", "Weak", "Strong",
            "Strong", "Weak", "Strong"
        ],
        "PlayTennis": [
            "No", "No", "Yes", "Yes", "Yes", "No",
            "Yes", "No", "Yes", "Yes", "Yes",
            "Yes", "Yes", "No"
        ]
    }

    table = pd.DataFrame(data)
    return table


def encode_data(table):
    x_text = table[["Outlook", "Temperature", "Humidity", "Wind"]]
    y_text = table["PlayTennis"]

    try:
        encoder_x = OneHotEncoder(sparse_output=False)
    except TypeError:
        encoder_x = OneHotEncoder(sparse=False)

    x_encoded = encoder_x.fit_transform(x_text)

    feature_names = encoder_x.get_feature_names_out(
        ["Outlook", "Temperature", "Humidity", "Wind"]
    )

    x = pd.DataFrame(x_encoded, columns=feature_names)

    encoder_y = LabelEncoder()
    y = pd.Series(encoder_y.fit_transform(y_text))

    return x, y, encoder_x, encoder_y, feature_names


def leave_one_out_predictions(model, x, y):
    loo = LeaveOneOut()

    actual_values = []
    predicted_values = []

    for train_index, test_index in loo.split(x):
        x_train = x.iloc[train_index]
        x_test = x.iloc[test_index]

        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        model.fit(x_train, y_train)

        prediction = model.predict(x_test)

        actual_values.append(y_test.iloc[0])
        predicted_values.append(prediction[0])

    accuracy = accuracy_score(actual_values, predicted_values)
    matrix = confusion_matrix(actual_values, predicted_values)

    correct_count = sum(1 for a, p in zip(actual_values, predicted_values) if a == p)
    total_count = len(actual_values)
    wrong_count = total_count - correct_count
    error_rate = wrong_count / total_count

    return actual_values, predicted_values, accuracy, matrix, correct_count, wrong_count, total_count, error_rate


def save_confusion_matrix(matrix, labels, title, filename):
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels
    )

    display.plot()
    plt.title(title)
    plt.savefig(os.path.join(folder, filename), dpi=300, bbox_inches="tight")
    plt.close()


def save_accuracy_comparison(dt_accuracy, nb_accuracy):
    classifiers = ["Decision Tree", "Naive Bayes"]
    accuracies = [dt_accuracy * 100, nb_accuracy * 100]

    plt.figure(figsize=(7, 5))
    plt.bar(classifiers, accuracies)
    plt.ylim(0, 100)
    plt.ylabel("Accuracy (%)")
    plt.title("Decision Tree vs Naive Bayes Accuracy")

    for i in range(len(accuracies)):
        plt.text(
            i,
            accuracies[i] + 1,
            str(round(accuracies[i], 2)) + "%",
            ha="center"
        )

    plt.savefig(os.path.join(folder, "playtennis_accuracy_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def print_slide_style_results(title, accuracy, correct_count, wrong_count, total_count, error_rate, matrix):
    print(title)
    print("-" * len(title))
    print("Evaluation Method: Leave-One-Out Cross Validation")
    print("Total tests:", total_count)
    print("Correct predictions:", str(correct_count) + " / " + str(total_count))
    print("Wrong predictions:", str(wrong_count) + " / " + str(total_count))
    print("Accuracy:", str(correct_count) + "/" + str(total_count), "=", round(accuracy, 4), "=", str(round(accuracy * 100, 2)) + "%")
    print("Error:", str(wrong_count) + "/" + str(total_count), "=", round(error_rate, 4), "=", str(round(error_rate * 100, 2)) + "%")
    print("Confusion Matrix:")
    print(matrix)


def decision_tree_part(table):
    x, y, encoder_x, encoder_y, feature_names = encode_data(table)

    model = DecisionTreeClassifier(criterion="entropy", random_state=42)

    actual, predicted, accuracy, matrix, correct_count, wrong_count, total_count, error_rate = leave_one_out_predictions(model, x, y)

    final_model = DecisionTreeClassifier(criterion="entropy", random_state=42)
    final_model.fit(x, y)

    class_names = list(encoder_y.classes_)

    plt.figure(figsize=(14, 8))
    plot_tree(
        final_model,
        feature_names=list(feature_names),
        class_names=class_names,
        filled=True,
        rounded=True
    )

    plt.title("Visualized Decision Tree for PlayTennis")
    plt.savefig(os.path.join(folder, "playtennis_decision_tree.png"), dpi=300, bbox_inches="tight")
    plt.close()

    rules = export_text(final_model, feature_names=list(feature_names))

    return final_model, actual, predicted, accuracy, matrix, rules, encoder_y, correct_count, wrong_count, total_count, error_rate


def naive_bayes_part(table):
    x, y, encoder_x, encoder_y, feature_names = encode_data(table)

    model = CategoricalNB()

    actual, predicted, accuracy, matrix, correct_count, wrong_count, total_count, error_rate = leave_one_out_predictions(model, x, y)

    return model, actual, predicted, accuracy, matrix, encoder_y, correct_count, wrong_count, total_count, error_rate


def main():
    table = get_data()

    table.to_csv(os.path.join(folder, "playtennis_dataset.csv"), index=False)

    dt_model, dt_actual, dt_predicted, dt_accuracy, dt_matrix, dt_rules, dt_encoder_y, dt_correct, dt_wrong, dt_total, dt_error = decision_tree_part(table)

    nb_model, nb_actual, nb_predicted, nb_accuracy, nb_matrix, nb_encoder_y, nb_correct, nb_wrong, nb_total, nb_error = naive_bayes_part(table)

    dt_predictions_text = dt_encoder_y.inverse_transform(dt_predicted)
    nb_predictions_text = nb_encoder_y.inverse_transform(nb_predicted)

    actual_text = dt_encoder_y.inverse_transform(dt_actual)

    comparison_table = table.copy()
    comparison_table["Actual"] = actual_text
    comparison_table["DecisionTreePrediction"] = dt_predictions_text
    comparison_table["NaiveBayesPrediction"] = nb_predictions_text

    comparison_table["DT_Result"] = [
        "Correct" if actual_text[i] == dt_predictions_text[i] else "Wrong"
        for i in range(len(actual_text))
    ]

    comparison_table["NB_Result"] = [
        "Correct" if actual_text[i] == nb_predictions_text[i] else "Wrong"
        for i in range(len(actual_text))
    ]

    comparison_table.to_csv(os.path.join(folder, "playtennis_comparison.csv"), index=False)

    class_labels = list(dt_encoder_y.classes_)

    save_confusion_matrix(
        dt_matrix,
        class_labels,
        "Decision Tree Confusion Matrix",
        "decision_tree_confusion_matrix.png"
    )

    save_confusion_matrix(
        nb_matrix,
        class_labels,
        "Naive Bayes Confusion Matrix",
        "naive_bayes_confusion_matrix.png"
    )

    save_accuracy_comparison(dt_accuracy, nb_accuracy)

    print()
    print_slide_style_results(
        "PART A - DECISION TREE CLASSIFICATION",
        dt_accuracy,
        dt_correct,
        dt_wrong,
        dt_total,
        dt_error,
        dt_matrix
    )

    print("\nDecision Tree Rules:")
    print(dt_rules)

    print()
    print_slide_style_results(
        "PART B - NAIVE BAYES CLASSIFICATION",
        nb_accuracy,
        nb_correct,
        nb_wrong,
        nb_total,
        nb_error,
        nb_matrix
    )

    print()
    print("COMPARISON BETWEEN DECISION TREE AND NAIVE BAYES")
    print("------------------------------------------------")
    print("Decision Tree:", str(dt_correct) + "/" + str(dt_total), "correct =", str(round(dt_accuracy * 100, 2)) + "%")
    print("Naive Bayes:", str(nb_correct) + "/" + str(nb_total), "correct =", str(round(nb_accuracy * 100, 2)) + "%")

    if dt_accuracy > nb_accuracy:
        print("Decision Tree performed better on this dataset.")
    elif nb_accuracy > dt_accuracy:
        print("Naive Bayes performed better on this dataset.")
    else:
        print("Both classifiers achieved the same accuracy.")

    print()
    print("PREDICTION COMPARISON TABLE")
    print("---------------------------")
    print(comparison_table.to_string(index=False))

    print()
    print("Files saved in outputs folder:")
    print("1. playtennis_dataset.csv")
    print("2. playtennis_comparison.csv")
    print("3. playtennis_decision_tree.png")
    print("4. decision_tree_confusion_matrix.png")
    print("5. naive_bayes_confusion_matrix.png")
    print("6. playtennis_accuracy_comparison.png")


if __name__ == "__main__":
    main()