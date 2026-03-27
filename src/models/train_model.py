from sklearn.ensemble import RandomForestClassifier

def train_models(X_train, y_train):

    print("Training models...")

    models = {}

    rf = RandomForestClassifier()
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    print("Training complete.")

    return models