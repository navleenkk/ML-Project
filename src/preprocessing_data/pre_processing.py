import pandas as pd

TRAIN_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/ann-train.data"
TEST_URL  = "https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/ann-test.data"

def preprocess_data():
    print("Loading thyroid dataset...")
    
    #downloads train and test data directly from UCI repository 
    train = pd.read_csv(TRAIN_URL, header=None, sep=r'\s+')
    test  = pd.read_csv(TEST_URL,  header=None, sep=r'\s+')

    #combine datasets
    n_train = len(train)
    df = pd.concat([train,test], ignore_index=True)
    print("Dataset shape: ", df.shape)

    #removes missing values
    df = df.dropna()

    #saves cleaned dataset
    df.to_csv("src/data/processed/thyroid_clean.csv", index=False)
    
    #splits data on original split 
    train_clean = df.iloc[:n_train].reset_index(drop=True)
    test_clean  = df.iloc[n_train:].reset_index(drop=True)
    print(f"Train: {train_clean.shape}, Test: {test_clean.shape}")
   
    print("Preprocessing complete.\n")
    return train_clean, test_clean