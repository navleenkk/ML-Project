from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def train_models(X_train, y_train):

    print("Training models...")

    models = {}

    rf = RandomForestClassifier()
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    xgb = XGBClassifier(eval_metric='logloss')
    xgb.fit(X_train, y_train)
    models["XGBoost"] = xgb

    print("Training complete.")

    return models