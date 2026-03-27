from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def evaluate_models(models, X_test, y_test):

    print("Evaluating models...")

    result = {}

    for name, model in models.items():

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        print(f"Model: {name}")
        print("Accuracy:", accuracy)
        print(classification_report(y_test, predictions))
        print("Confusion Matric: \n", confusion_matrix(y_test, predictions))
        print("----------------------------")

        result[name] = (predictions, accuracy)

    return result