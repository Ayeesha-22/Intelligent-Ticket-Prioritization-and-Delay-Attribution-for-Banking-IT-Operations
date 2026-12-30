import pandas as pd
# 1. Load Dataset
df = pd.read_csv(r"C:\Users\Netmeds\Desktop\Intelligent Ticket Prioritization and Delay Attribution for Banking IT Operations\Backend\Datasets\Finance_IT.csv")
print("Original Dataset:", df.shape)
# 2. Data Cleaning
df = df.drop_duplicates()
df = df.dropna()
print("Data Cleaning Completed")

# 3. Data Transformation
df["created_date"] = pd.to_datetime(df["created_date"])
df["created_year"] = df["created_date"].dt.year
df["created_month"] = df["created_date"].dt.month
# Remove original date column
df = df.drop("created_date", axis=1)
# Convert text columns into numerical values
columns = df.select_dtypes(include="object").columns.drop("ticket_id")
df = pd.get_dummies(df, columns=columns, dtype=int)
print("Data Transformation Completed")

# 4. Save New CSV File
df.to_csv("Finance_IT_preprocessed.csv", index=False)
print("New CSV File Saved Successfully!")
print("Final Dataset:", df.shape)                 