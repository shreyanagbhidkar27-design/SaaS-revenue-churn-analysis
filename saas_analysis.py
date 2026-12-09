import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter


# ============================================
# SaaS ANALYTICS PROJECT
# ============================================

print("================================")
print("SaaS Analytics Project Started!")
print("================================")
print("Python environment is ready.")


# ============================================
# REPRODUCIBILITY
# ============================================

np.random.seed(42)


# ============================================
# PROJECT PATHS
# ============================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)


# ============================================
# NUMBER OF CUSTOMERS
# ============================================

N = 5000


# ============================================
# CUSTOMER IDs
# ============================================

customer_ids = [
    f"CUST-{i:05d}"
    for i in range(1, N + 1)
]


# ============================================
# SIGNUP DATES
# ============================================

signup_dates = pd.to_datetime(
    np.random.choice(
        pd.date_range(
            "2021-01-01",
            "2025-12-31"
        ),
        size=N
    )
)


# ============================================
# SUBSCRIPTION PLANS
# ============================================

plans = np.random.choice(
    ["Basic", "Pro", "Enterprise"],
    size=N,
    p=[0.45, 0.40, 0.15]
)


# ============================================
# MONTHLY REVENUE BASED ON PLAN
# INR
# ============================================

monthly_revenue = np.where(
    plans == "Basic",
    np.random.uniform(1600, 4000, N),
    np.where(
        plans == "Pro",
        np.random.uniform(5000, 12500, N),
        np.random.uniform(16500, 41500, N)
    )
)


# ============================================
# COUNTRIES
# ============================================

countries = np.random.choice(
    [
        "USA",
        "UK",
        "Canada",
        "India",
        "Germany",
        "Australia",
        "Singapore"
    ],
    size=N,
    p=[0.30, 0.12, 0.10, 0.20, 0.10, 0.10, 0.08]
)


# ============================================
# INDUSTRIES
# ============================================

industries = np.random.choice(
    [
        "Technology",
        "Finance",
        "Healthcare",
        "Retail",
        "Education",
        "Marketing"
    ],
    size=N
)


# ============================================
# PAYMENT METHODS
# ============================================

payment_methods = np.random.choice(
    [
        "Credit Card",
        "PayPal",
        "Bank Transfer",
        "Debit Card"
    ],
    size=N,
    p=[0.50, 0.20, 0.15, 0.15]
)


# ============================================
# ACQUISITION CHANNELS
# ============================================

acquisition_channels = np.random.choice(
    [
        "Organic Search",
        "Paid Ads",
        "Referral",
        "Social Media",
        "Partner"
    ],
    size=N,
    p=[0.30, 0.20, 0.20, 0.15, 0.15]
)


# ============================================
# CHURN STATUS
# ============================================

churn_probability = np.where(
    plans == "Basic",
    0.25,
    np.where(
        plans == "Pro",
        0.18,
        0.10
    )
)

churned = np.random.random(N) < churn_probability


# ============================================
# CHURN DATES
# ============================================

churn_dates = pd.Series(
    pd.NaT,
    index=range(N),
    dtype="datetime64[ns]"
)

for i in range(N):

    if churned[i]:

        signup = signup_dates[i]

        max_date = min(
            signup + pd.Timedelta(days=1000),
            pd.Timestamp("2025-12-31")
        )

        if max_date > signup:

            days = np.random.randint(
                30,
                max(31, (max_date - signup).days + 1)
            )

            churn_dates.iloc[i] = (
                signup +
                pd.Timedelta(days=int(days))
            )


# ============================================
# CREATE DATASET
# ============================================

df = pd.DataFrame({
    "Customer ID": customer_ids,
    "Signup Date": signup_dates,
    "Churn Date": churn_dates,
    "Subscription Plan": plans,
    "Monthly Revenue": np.round(monthly_revenue, 2),
    "Country": countries,
    "Industry": industries,
    "Payment Method": payment_methods,
    "Acquisition Channel": acquisition_channels
})


# ============================================
# SAVE DATASET
# ============================================

output_file = DATA_DIR / "saas_customer_data.csv"

df.to_csv(
    output_file,
    index=False
)


print()
print("Dataset created successfully!")
print(f"Customers: {len(df):,}")
print(f"Saved to: {output_file}")


print()
print("First 5 customers:")
print(df.head())


print()
print("Dataset shape:")
print(df.shape)


print()
print("================================")
print("Dataset generation complete!")
print("================================")


# ============================================
# SaaS REVENUE & CHURN ANALYSIS
# ============================================

print()
print("================================")
print("Starting SaaS Revenue Analysis")
print("================================")


# ============================================
# LOAD DATASET
# ============================================

df = pd.read_csv(output_file)


# ============================================
# CONVERT DATE COLUMNS
# ============================================

df["Signup Date"] = pd.to_datetime(
    df["Signup Date"]
)

df["Churn Date"] = pd.to_datetime(
    df["Churn Date"]
)


# ============================================
# 1. KEY BUSINESS METRICS
# ============================================

total_customers = len(df)

total_mrr = df["Monthly Revenue"].sum()

average_revenue = df["Monthly Revenue"].mean()

churned_customers = df["Churn Date"].notna().sum()

churn_rate = (
    churned_customers /
    total_customers
) * 100


print()
print("--- Key Business Metrics ---")

print(
    f"Total Customers: "
    f"{total_customers:,}"
)

print(
    f"Total MRR: "
    f"₹{total_mrr:,.2f}"
)

print(
    f"Average Revenue per Customer: "
    f"₹{average_revenue:,.2f}"
)

print(
    f"Churned Customers: "
    f"{churned_customers:,}"
)

print(
    f"Churn Rate: "
    f"{churn_rate:.2f}%"
)


# ============================================
# 2. REVENUE BY SUBSCRIPTION PLAN
# ============================================

revenue_by_plan = (
    df.groupby("Subscription Plan")[
        "Monthly Revenue"
    ]
    .sum()
    .sort_values(ascending=False)
)


# ============================================
# 3. CUSTOMERS BY COUNTRY
# ============================================

customers_by_country = (
    df["Country"]
    .value_counts()
)

print()
print("--- Customers by Country ---")
print(customers_by_country)


# ============================================
# 4. CUSTOMERS BY ACQUISITION CHANNEL
# ============================================

customers_by_channel = (
    df["Acquisition Channel"]
    .value_counts()
)

print()
print("--- Customers by Acquisition Channel ---")
print(customers_by_channel)


# ============================================
# 5. CHURN BY SUBSCRIPTION PLAN
# ============================================

churn_by_plan = (
    df.groupby("Subscription Plan")
    .agg(
        Total_Customers=(
            "Customer ID",
            "count"
        ),

        Churned_Customers=(
            "Churn Date",
            lambda x: x.notna().sum()
        )
    )
)

churn_by_plan["Churn Rate (%)"] = (
    churn_by_plan["Churned_Customers"]
    /
    churn_by_plan["Total_Customers"]
    *
    100
)


print()
print("--- Churn by Subscription Plan ---")
print(churn_by_plan)


# ============================================
# 6. CHURN BY COUNTRY
# ============================================

churn_by_country = (
    df.groupby("Country")
    .agg(
        Total_Customers=(
            "Customer ID",
            "count"
        ),

        Churned_Customers=(
            "Churn Date",
            lambda x: x.notna().sum()
        )
    )
)

churn_by_country["Churn Rate (%)"] = (
    churn_by_country["Churned_Customers"]
    /
    churn_by_country["Total_Customers"]
    *
    100
)

churn_by_country = (
    churn_by_country
    .sort_values(
        "Churn Rate (%)",
        ascending=False
    )
)


print()
print("--- Churn by Country ---")
print(churn_by_country)


# ============================================
# 7. CHURN BY ACQUISITION CHANNEL
# ============================================

churn_by_channel = (
    df.groupby("Acquisition Channel")
    .agg(
        Total_Customers=(
            "Customer ID",
            "count"
        ),

        Churned_Customers=(
            "Churn Date",
            lambda x: x.notna().sum()
        )
    )
)

churn_by_channel["Churn Rate (%)"] = (
    churn_by_channel["Churned_Customers"]
    /
    churn_by_channel["Total_Customers"]
    *
    100
)

churn_by_channel = (
    churn_by_channel
    .sort_values(
        "Churn Rate (%)",
        ascending=False
    )
)


print()
print("--- Churn by Acquisition Channel ---")
print(churn_by_channel)


# ============================================
# 8. SAVE ANALYSIS RESULTS
# ============================================

analysis_path = (
    DATA_DIR / "analysis_results"
)

analysis_path.mkdir(
    parents=True,
    exist_ok=True
)


revenue_by_plan.to_csv(
    analysis_path /
    "revenue_by_plan.csv"
)

customers_by_country.to_csv(
    analysis_path /
    "customers_by_country.csv"
)

customers_by_channel.to_csv(
    analysis_path /
    "customers_by_channel.csv"
)

churn_by_plan.to_csv(
    analysis_path /
    "churn_by_plan.csv"
)

churn_by_country.to_csv(
    analysis_path /
    "churn_by_country.csv"
)

churn_by_channel.to_csv(
    analysis_path /
    "churn_by_channel.csv"
)


print()
print("================================")
print("Analysis completed successfully!")
print(
    f"Results saved to: "
    f"{analysis_path}"
)
print("================================")


# ============================================
# VISUALIZATION
# ============================================

print()
print("================================")
print("Creating Visualizations...")
print("================================")


# ============================================
# CREATE CHARTS DIRECTORY
# ============================================

charts_dir = (
    PROJECT_DIR /
    "data" /
    "charts"
)

charts_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================
# VISUALIZATION STYLE
# ============================================

sns.set_theme(
    style="whitegrid"
)


# ============================================
# CREATE CHURN FLAG
# ============================================

# A customer is considered churned when
# their Churn Date is available.

df["Churn Flag"] = (
    df["Churn Date"]
    .notna()
    .astype(int)
)


print(
    f"\nChurn records identified: "
    f"{df['Churn Flag'].sum():,}"
)


# ============================================
# 1. REVENUE BY SUBSCRIPTION PLAN
# ============================================

revenue_by_plan = (
    df.groupby("Subscription Plan")[
        "Monthly Revenue"
    ]
    .sum()
    .sort_values(ascending=False)
)


plt.figure(figsize=(10, 6))

ax = sns.barplot(
    x=revenue_by_plan.index,
    y=revenue_by_plan.values
)


plt.title(
    "Revenue by Subscription Plan",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel(
    "Subscription Plan"
)

plt.ylabel(
    "Total Monthly Revenue (₹)"
)


# Format Y-axis as INR
ax.yaxis.set_major_formatter(
    FuncFormatter(
        lambda x, pos: f"₹{x:,.0f}"
    )
)


# Add values above bars
for i, value in enumerate(
    revenue_by_plan.values
):

    ax.text(
        i,
        value,
        f"₹{value:,.0f}",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold"
    )


plt.xticks(
    rotation=0
)

plt.tight_layout()


plt.savefig(
    charts_dir /
    "revenue_by_subscription_plan.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================
# 2. CHURN RATE BY SUBSCRIPTION PLAN
# ============================================

churn_by_plan_chart = (
    df.groupby("Subscription Plan")[
        "Churn Flag"
    ]
    .mean()
    .sort_values(ascending=False)
    * 100
)


plt.figure(figsize=(10, 6))

ax = sns.barplot(
    x=churn_by_plan_chart.index,
    y=churn_by_plan_chart.values
)


plt.title(
    "Churn Rate by Subscription Plan",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel(
    "Subscription Plan"
)

plt.ylabel(
    "Churn Rate (%)"
)


# Add percentage labels
for i, value in enumerate(
    churn_by_plan_chart.values
):

    ax.text(
        i,
        value,
        f"{value:.1f}%",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold"
    )


plt.xticks(
    rotation=0
)

plt.tight_layout()


plt.savefig(
    charts_dir /
    "churn_rate_by_subscription_plan.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================
# 3. CUSTOMERS BY COUNTRY
# ============================================
# ============================================
# 3. CUSTOMERS BY COUNTRY
# ============================================

customers_by_country_chart = (
    df["Country"]
    .value_counts()
)


plt.figure(figsize=(10, 6))

ax = sns.barplot(
    x=customers_by_country_chart.values,
    y=customers_by_country_chart.index
)


plt.title(
    "Customers by Country",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel(
    "Number of Customers"
)

plt.ylabel(
    "Country"
)


# Add customer count labels
for i, value in enumerate(
    customers_by_country_chart.values
):

    ax.text(
        value + 15,
        i,
        f"{value:,}",
        va="center",
        fontsize=10,
        fontweight="bold"
    )


# Give labels some extra space on the right
ax.set_xlim(
    0,
    customers_by_country_chart.max() * 1.12
)


plt.tight_layout()


plt.savefig(
    charts_dir /
    "customers_by_country.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================
# 4. CUSTOMERS BY ACQUISITION CHANNEL
# ============================================

customers_by_channel_chart = (
    df["Acquisition Channel"]
    .value_counts()
)


plt.figure(figsize=(10, 6))

ax = sns.barplot(
    x=customers_by_channel_chart.index,
    y=customers_by_channel_chart.values
)


plt.title(
    "Customers by Acquisition Channel",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel(
    "Acquisition Channel"
)

plt.ylabel(
    "Number of Customers"
)


# Add customer count labels
for i, value in enumerate(
    customers_by_channel_chart.values
):

    ax.text(
        i,
        value,
        f"{value:,}",
        ha="center",
        va="bottom",
        fontsize=10
    )


plt.xticks(
    rotation=30
)

plt.tight_layout()


plt.savefig(
    charts_dir /
    "customers_by_acquisition_channel.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================
# 5. CHURN RATE BY ACQUISITION CHANNEL
# ============================================

churn_by_channel_chart = (
    df.groupby("Acquisition Channel")[
        "Churn Flag"
    ]
    .mean()
    .sort_values(ascending=False)
    * 100
)


plt.figure(figsize=(10, 6))

ax = sns.barplot(
    x=churn_by_channel_chart.index,
    y=churn_by_channel_chart.values
)


plt.title(
    "Churn Rate by Acquisition Channel",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel(
    "Acquisition Channel"
)

plt.ylabel(
    "Churn Rate (%)"
)


# Add percentage labels
for i, value in enumerate(
    churn_by_channel_chart.values
):

    ax.text(
        i,
        value,
        f"{value:.1f}%",
        ha="center",
        va="bottom",
        fontsize=10
    )


plt.xticks(
    rotation=30
)

plt.tight_layout()


plt.savefig(
    charts_dir /
    "churn_rate_by_acquisition_channel.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================
# 6. REVENUE DISTRIBUTION
# ============================================

plt.figure(figsize=(10, 6))

ax = sns.histplot(
    df["Monthly Revenue"],
    bins=30,
    kde=True
)


plt.title(
    "Monthly Revenue Distribution",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel(
    "Monthly Revenue (₹)"
)

plt.ylabel(
    "Number of Customers"
)


# Format X-axis as INR
ax.xaxis.set_major_formatter(
    FuncFormatter(
        lambda x, pos: f"₹{x:,.0f}"
    )
)


plt.tight_layout()


plt.savefig(
    charts_dir /
    "revenue_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================
# COMPLETION MESSAGE
# ============================================

print()
print("Charts created successfully!")

print()
print("Charts saved to:")
print(charts_dir)

print()
print("Generated chart files:")

for filename in sorted(
    charts_dir.iterdir()
):

    if filename.suffix == ".png":
        print(f"- {filename.name}")


print()
print("================================")
print("Visualization completed successfully!")
print("================================")