import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

CLASS_NAMES = ["normal", "hyperfunction", "subnormal"]
COLORS = ["#3498db", "#2ecc71", "#e74c3c"]

def plot_model_performance(results, save_path="reports/figures/model_accuracy.png"):
    names = list(results.keys())
    accuracies = [results[name]["accuracy"] for name in names]
 
    plt.figure(figsize=(8, 5))
    plt.bar(names, accuracies, color=COLORS)
    plt.ylim(0, 1.1)
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.savefig(save_path)
    plt.show()
 
 
def plot_confusion_matrix(y_test, predictions, model_name, save_path):
    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(save_path)
    plt.show()
 

def plot_roc_curves(models, X_test, y_test, save_path="reports/figures/roc_curves.png"):
    y_bin = label_binarize(y_test, classes=[0, 1, 2])

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        ax = axes[cls_idx]
        for (name, model), color in zip(models.items(), COLORS):
            y_prob = model.predict_proba(X_test)[:, cls_idx]
            fpr, tpr, _ = roc_curve(y_bin[:, cls_idx], y_prob)
            ax.plot(fpr, tpr, color=color, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], "k--")
        ax.set_title(cls_name)
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.legend(fontsize=8)

    plt.suptitle("ROC Curves")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()