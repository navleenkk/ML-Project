import pandas as pd

def preprocess_data():
    print("Loading thyroid dataset...")

    train = pd.read_csv(
    "src/data/raw/ann-train.data",
    header=None,
    sep=r'\s+'
    )

    test = pd.read_csv(
    "src/data/raw/ann-test.data",
    header=None,
    sep=r'\s+'
    )
    
    #combine datasets
    df = pd.concat([train,test], ignore_index=True)
    print("Dataset shape: ", df.shape)

    #remove missing values
    df = df.dropna()

    #save cleaned dataset
    df.to_csv("src/data/processed/thyroid_clean.csv", index=False)

    print("Preprocessing complete.")

    return df