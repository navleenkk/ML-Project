from sklearn.metrics import accuracy_score, classification_report

def evaluate_models(models, X_test, y_test):

    print("\nEvaluating models...\n")

    results = {}

    for name, model in models.items():

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        print(name)
        print("Accuracy:", accuracy)
        print(classification_report(y_test, predictions))
        print("----------------------------")

        results[name] = (predictions, accuracy)

    return results