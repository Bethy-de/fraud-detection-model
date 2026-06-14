from pathlib import Path

from src.data_pipeline import (
    PROCESSED_DIR,
    RAW_DIR,
    clean_creditcard_data,
    clean_ecom_data,
    load_creditcard_data,
    load_ecom_data,
    load_ip_map,
    save_dataframe,
)


def main() -> None:
    RAW_DIR = Path("data/raw")
    PROCESSED_DIR = Path("data/processed")

    print("Loading raw datasets...")
    df_ecom = load_ecom_data(RAW_DIR)
    df_ip = load_ip_map(RAW_DIR)
    df_credit = load_creditcard_data(RAW_DIR)

    print("Cleaning e-commerce fraud dataset...")
    df_ecom_clean = clean_ecom_data(df_ecom, df_ip)
    save_dataframe(df_ecom_clean, PROCESSED_DIR / "fraud_data_processed.csv")

    print("Cleaning credit card fraud dataset...")
    df_credit_clean = clean_creditcard_data(df_credit)
    save_dataframe(df_credit_clean, PROCESSED_DIR / "creditcard_processed.csv")

    print("Processed files saved to data/processed/")


if __name__ == "__main__":
    main()
