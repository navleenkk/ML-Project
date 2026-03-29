import pandas as pd

TRAIN_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/ann-train.data"
TEST_URL  = "https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/ann-test.data"

def preprocess_data():
    print("Loading thyroid dataset...")

    train = pd.read_csv(TRAIN_URL, header=None, sep=r'\s+')
    test  = pd.read_csv(TEST_URL,  header=None, sep=r'\s+')

    #combine datasets
    n_train = len(train)
    df = pd.concat([train,test], ignore_index=True)
    print("Dataset shape: ", df.shape)

    #remove missing values
    df = df.dropna()

    #save cleaned dataset
    df.to_csv("src/data/processed/thyroid_clean.csv", index=False)
    
    train_clean = df.iloc[:n_train].reset_index(drop=True)
    test_clean  = df.iloc[n_train:].reset_index(drop=True)
    print(f"Train: {train_clean.shape}, Test: {test_clean.shape}")
   
    print("Preprocessing complete.\n")
    return train_clean, test_clean