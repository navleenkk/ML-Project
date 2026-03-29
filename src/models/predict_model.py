from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import cross_val_score
import numpy as np

CLASS_NAMES = ["normal", "hyperfunction", "subnormal"]

def evaluate_models(models, X_test, y_test, X_train=None, y_train=None):

    print("Evaluating models...")
    result = {}
    
    for name, model in models.items():
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        y_prob = model.predict_proba(X_test)
        roc_auc = roc_auc_score(y_test, y_prob, average="weighted", multi_class="ovr")  #compares each class against other 2

        print(f"\n{'-'*50}")
        print(f"Model: {name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(classification_report(y_test, predictions,target_names=CLASS_NAMES))
        print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))
 
        if X_train is not None:
            cv = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_weighted")  #5 fold cv on training data to check for overfitting 
            print(f"CV F1 (weighted): {cv.mean():.4f} ± {cv.std():.4f}")                #if cv score> test score, model overfitted
 
        result[name] = {
            "predictions": predictions,
            "accuracy": accuracy,
            "roc_auc": roc_auc,
        }
    return result