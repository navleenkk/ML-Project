from preprocessing_data.pre_processing import preprocess_data
from feature_engineering.build_features import build_features
from models.train_model import train_models
from models.predict_model import evaluate_models
from visualization.visualize import(plot_model_performance, plot_confusion_matrix, plot_roc_curves)

def main():
    print("Starting...\n")
 
    train_df, test_df = preprocess_data()
    X_train, X_test, y_train, y_test = build_features(train_df, test_df)
    models = train_models(X_train, y_train)
    results = evaluate_models(models, X_test, y_test, X_train, y_train)
    plot_model_performance(results, save_path="reports/figures/model_accuracy.png")
 
    for name, data in results.items():
        plot_confusion_matrix(
            y_test,
            data["predictions"],
            name,
            save_path=f"reports/figures/{name.lower().replace(' ', '_')}_cm.png"
        )
 
    plot_roc_curves(models, X_test, y_test, save_path="reports/figures/roc_curves.png")
 
    print("\nCompleted successfully.")

if __name__ == "__main__":
    main()