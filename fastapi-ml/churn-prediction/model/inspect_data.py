from pathlib import Path

import pandas as pd


DATA_FILE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "Telco-Customer-Churn.csv"
)


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    required_columns = {
        "customerID",
        "tenure",
        "Contract",
        "MonthlyCharges",
        "TotalCharges",
        "Churn",
    }
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {sorted(missing_columns)}")

    # Convert blank or invalid TotalCharges entries to missing values first.
    total_charges = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank_charge_count = int(total_charges.isna().sum())

    # Check the observed pattern before treating missing charges as zero.
    blank_charge_rows = df.loc[total_charges.isna()]
    blank_rows_have_zero_tenure = (
        pd.to_numeric(blank_charge_rows["tenure"], errors="coerce").eq(0).all()
    )

    print(f"Dataset: {DATA_FILE}")
    print(f"Rows and columns: {df.shape}")
    print(f"Duplicate customer IDs: {df['customerID'].duplicated().sum()}")
    print(f"Blank/invalid TotalCharges before cleaning: {blank_charge_count}")
    print(f"All blank-charge rows have tenure 0: {blank_rows_have_zero_tenure}")

    if blank_charge_count and not blank_rows_have_zero_tenure:
        raise ValueError(
            "Some rows have blank TotalCharges but nonzero tenure. "
            "Review these rows before deciding how to clean them."
        )

    # In this dataset, blank TotalCharges rows have zero tenure,
    # so treat their accumulated charges as zero for this analysis.
    df["TotalCharges"] = total_charges.fillna(0)

    print(
        "Missing TotalCharges after cleaning:",
        int(df["TotalCharges"].isna().sum()),
    )

    print("\nChurn counts:")
    print(df["Churn"].value_counts())

    print("\nChurn rate by contract:")
    churn_rate_by_contract = (
        df.groupby("Contract", observed=True)["Churn"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
        .round(3)
    )
    print(churn_rate_by_contract)

    print("\nAverage tenure by churn outcome:")
    print(df.groupby("Churn", observed=True)["tenure"].mean().round(1))

    print("\nAverage monthly charges by churn outcome:")
    print(df.groupby("Churn", observed=True)["MonthlyCharges"].mean().round(2))


if __name__ == "__main__":
    main()