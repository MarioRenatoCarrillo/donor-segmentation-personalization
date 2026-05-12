import pandas as pd

DATA_PATH = "data/donors_synthetic.csv"

def main():
    df = pd.read_csv(DATA_PATH)

    print("\n==============================")
    print("DATASET OVERVIEW")
    print("==============================")
    print(df.head())

    print("\nShape:")
    print(df.shape)

    print("\n==============================")
    print("COLUMN TYPES")
    print("==============================")
    print(df.dtypes)

    print("\n==============================")
    print("MISSING VALUES")
    print("==============================")
    missing = pd.DataFrame({
        "missing_count": df.isnull().sum(),
        "missing_percent": df.isnull().mean() * 100
    })

    print(missing.sort_values(
        by="missing_percent",
        ascending=False
    ))

    print("\n==============================")
    print("SUMMARY STATISTICS")
    print("==============================")
    print(df.describe())

if __name__ == "__main__":
    main()

