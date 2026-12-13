"""Task 1: Load, clean, and explore Malligai Fibernet customer data."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_raw(path):
    """Read the raw customer CSV file with every value preserved as text."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (Gemini), checked by me
def clean_customers(raw):
    """Return a new cleaned customer DataFrame by applying rules R1 to R8 in order."""
    df = raw.copy()
    original_columns = list(raw.columns)

    # R1: Strip leading and trailing whitespace from every string cell.
    for col in df.columns:
        df[col] = df[col].apply(lambda val: val.strip() if isinstance(val, str) else val)

    # R2: Convert plan and area_type into Title Case.
    df["plan"] = df["plan"].astype(str).str.title()
    df["area_type"] = df["area_type"].astype(str).str.title()

    # R3: Parse monthly_fee into an integer by removing 'Rs' and commas.
    df["monthly_fee"] = (
        df["monthly_fee"]
        .astype(str)
        .str.replace("Rs", "", case=False, regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    # R4: Map churned Yes/No (case-insensitive) to 1/0 and drop invalid or empty rows.
    churn_map = {"yes": 1, "no": 0}
    mapped_churn = df["churned"].astype(str).str.strip().str.lower().map(churn_map)
    df = df[mapped_churn.notna()].copy()
    df["churned"] = mapped_churn[mapped_churn.notna()].astype(int)

    # R5: Drop duplicate customer_id values, keeping the first occurrence.
    df = df.drop_duplicates(subset=["customer_id"], keep="first").copy()

    # R6: Keep rows where tenure_months is a whole number >= 1, then convert to int.
    tenure_num = pd.to_numeric(df["tenure_months"], errors="coerce")
    valid_tenure = tenure_num.notna() & (tenure_num >= 1) & (tenure_num % 1 == 0)
    df = df[valid_tenure].copy()
    df["tenure_months"] = tenure_num[valid_tenure].astype(int)

    # R7: Convert avg_speed_mbps to numeric while keeping missing values as NaN.
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8: Convert count columns to int and return original 13 columns with reset index.
    int_columns = ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]
    for col in int_columns:
        df[col] = pd.to_numeric(df[col]).astype(int)

    return df[original_columns].reset_index(drop=True)


def churn_rate_by(df, column):
    """Return churn rate (%) per category rounded to 1 decimal, sorted by index."""
    rates = (df.groupby(column)["churned"].mean() * 100).round(1)
    return rates.sort_index()


def _save_eda_charts(clean_df, out_dir):
    """Save the side-by-side EDA bar charts (out/eda.png) and an extra report chart."""
    by_payment = churn_rate_by(clean_df, "payment_mode")
    by_calls = churn_rate_by(clean_df, "support_calls_last_3m")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].bar(by_payment.index.astype(str), by_payment.values, color=["#2b6cb0", "#e53e3e", "#38a169"])
    axes[0].set_title("Churn Rate (%) by Payment Mode")
    axes[0].set_xlabel("Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, max(by_payment.values.max() + 10, 50))
    for idx, val in enumerate(by_payment.values):
        axes[0].text(idx, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    axes[1].bar(by_calls.index.astype(str), by_calls.values, color="#dd6b20")
    axes[1].set_title("Churn Rate (%) by Support Calls (Last 3 Months)")
    axes[1].set_xlabel("Support Calls (Last 3m)")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, max(by_calls.values.max() + 10, 80))
    for idx, val in enumerate(by_calls.values):
        axes[1].text(idx, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "eda.png", dpi=150)
    plt.close(fig)

    # Additional chart for the final report: churn rate by plan and area type.
    by_plan = churn_rate_by(clean_df, "plan")
    by_area_type = churn_rate_by(clean_df, "area_type")

    fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4.2))
    axes2[0].bar(by_plan.index.astype(str), by_plan.values, color="#3182ce")
    axes2[0].set_title("Churn Rate (%) by Plan")
    axes2[0].set_xlabel("Plan")
    axes2[0].set_ylabel("Churn Rate (%)")
    axes2[0].set_ylim(0, max(by_plan.values.max() + 10, 45))
    for idx, val in enumerate(by_plan.values):
        axes2[0].text(idx, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    axes2[1].bar(by_area_type.index.astype(str), by_area_type.values, color="#805ad5")
    axes2[1].set_title("Churn Rate (%) by Area Type")
    axes2[1].set_xlabel("Area Type")
    axes2[1].set_ylabel("Churn Rate (%)")
    axes2[1].set_ylim(0, max(by_area_type.values.max() + 10, 45))
    for idx, val in enumerate(by_area_type.values):
        axes2[1].text(idx, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    fig2.tight_layout()
    fig2.savefig(out_dir / "eda_extra.png", dpi=150)
    plt.close(fig2)


def main(argv=None):
    """Run data cleaning and EDA, save outputs, and print summary metrics."""
    args = sys.argv[1:] if argv is None else list(argv)
    csv_path = args[0] if args else "data/customers.csv"

    raw = load_raw(csv_path)
    clean = clean_customers(raw)

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)

    clean.to_csv(out_dir / "customers_clean.csv", index=False)
    _save_eda_charts(clean, out_dir)

    churn_pct = round(clean["churned"].mean() * 100, 1)
    missing_speed = int(clean["avg_speed_mbps"].isna().sum())

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {churn_pct:.1f}%")
    print(f"Missing avg_speed_mbps: {missing_speed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
