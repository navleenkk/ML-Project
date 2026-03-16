from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def build_features(df):

    print("Building features...")

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_train, y_test