from src.data import load_data
from src.model import train_and_save

def main():
    df = load_data()
    print(f"Dataset shape: {df.shape}")
    print("\nFirst five rows:")
    print(df.head())
    print("\nMissing values:")
    print(df.isna().sum().sort_values(ascending=False).head(10))

    results, best_name, metadata = train_and_save(df)

    print("\nModel comparison (lower MAE/RMSE is better):")
    print(results.to_string(index=False))
    print(f"\nSaved best model: {best_name}")
    print("Model and metadata saved in the artifacts/ folder.")

if __name__ == "__main__":
    main()
