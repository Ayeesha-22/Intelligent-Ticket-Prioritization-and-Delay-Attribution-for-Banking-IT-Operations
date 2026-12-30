import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load Dataset
df = pd.read_csv(r"C:\Users\Netmeds\Desktop\Intelligent Ticket Prioritization and Delay Attribution for Banking IT Operations\Backend\Datasets\Processed\Finance_IT_preprocessed.csv")
print("Original Dataset:",df.shape)


# 2. Create New Features

# Create weekend column
df["is_weekend"] = (
    df["created_day_of_week_Saturday"] |
    df["created_day_of_week_Sunday"]
).astype(int)

# Create critical priority column
df["is_critical_priority"] = df["priority_P1-Critical"]

print("New Features Created")


# 3. Select Input Features Automatically

columns_to_drop = [
    "ticket_id",
    "sla_breached",
    "num_reassignments",
    "escalation_count",
    "time_to_first_response_hrs",
    "num_interactions",
    "num_status_changes",
    "assignment_group_Application Support",
    "assignment_group_Database Administration",
    "assignment_group_End-User Computing",
    "assignment_group_L1 Service Desk",
    "assignment_group_L2 Infrastructure",
    "assignment_group_L3 Engineering",
    "assignment_group_Network Operations",
    "assignment_group_Security Operations",
    "initial_assignment_correct_No",
    "initial_assignment_correct_Yes",
    "resolver_experience_level_Expert",
    "resolver_experience_level_Junior",
    "resolver_experience_level_Mid-Level",
    "resolver_experience_level_Senior",
    "resolution_team_region_APAC",
    "resolution_team_region_Americas",
    "resolution_team_region_EMEA",
    "first_response_sla_breached_No",
    "first_response_sla_breached_Yes"
]

X = df.drop(columns=columns_to_drop, errors="ignore")

print("Input Features:", X.shape)


# 4. Identify Target Column

y = df["sla_breached"]

print("Target Column: sla_breached")


# 5. Split Data into Training and Testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 6. Display Final Output

print("\nFeature Engineering Completed!")

print("Training Input:", X_train.shape)
print("Testing Input:", X_test.shape)

print("Training Output:", y_train.shape)
print("Testing Output:", y_test.shape)
