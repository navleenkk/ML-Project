from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier



def train_models(X_train, y_train):

    print("Training models...")
    models = {}
    
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42, class_weight="balanced"), #accounts for imbalanced dataset 
        param_grid={
            "n_estimators": [50, 100, 200],
            "max_depth":    [5, 10, None],
        },
        cv=3,                       #finds best hyperparameters using 3 fold cv 
        scoring="f1_weighted",      #scoring on weighted f1 accounting for class imbalance
        n_jobs=-1,
        verbose=1,
    )
    rf_grid.fit(X_train, y_train)
    print("Best RF params:", rf_grid.best_params_)
    models["Random Forest"] = rf_grid.best_estimator_
    

    xgb_grid = GridSearchCV(
        XGBClassifier(
            objective="multi:softmax",
            num_class=3,
            eval_metric="mlogloss",
            random_state=42,
            verbosity=0,
            n_jobs=-1,
        ),
        param_grid={
            "max_depth":     [3, 5, 7],
            "learning_rate": [0.05, 0.1, 0.2],
            "n_estimators":  [50, 100, 200],
        },
        cv=3,
        scoring="f1_weighted",
        n_jobs=-1,
        verbose=1,
    )
    xgb_grid.fit(X_train, y_train)
    print("Best XGB params:", xgb_grid.best_params_)
    models["XGBoost"] = xgb_grid.best_estimator_

    nn = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        alpha=0.001,
        max_iter=500,
        random_state=42
    )
    nn.fit(X_train, y_train)
    models["Neural Network"] = nn

    print("Training complete.")

    return models