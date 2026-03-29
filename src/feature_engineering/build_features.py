from sklearn.preprocessing import StandardScaler

def build_features(train_df, test_df):

    print("Building features...")

    X_train = train_df.iloc[:, :-1]
    y_train = train_df.iloc[:, -1] - 1 #subtract one to convert classes from 1/2/3 to 0/1/2 for sklearn

    X_test  = test_df.iloc[:, :-1]
    y_test  = test_df.iloc[:, -1] - 1 #subtract one to convert classes from 1/2/3 to 0/1/2 for sklearn
 
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)   
    X_test  = scaler.transform(X_test)      
 
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"Classes: {sorted(y_train.unique())}\n")
    
    return X_train, X_test, y_train, y_test