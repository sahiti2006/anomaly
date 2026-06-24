import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ==========================
# 1. Load Data
# ==========================
train = pd.read_csv("UNSW_NB15_training-set.csv")
test = pd.read_csv("UNSW_NB15_testing-set.csv")

print("Training Shape:", train.shape)
print("Testing Shape:", test.shape)


train = train.drop_duplicates()
test = test.drop_duplicates()

print("Duplicates removed!")

# ==========================
# 3. Handle Missing Values
# ==========================

# Numerical columns
num_cols = train.select_dtypes(include=['int64', 'float64']).columns

for col in num_cols:
    train[col] = train[col].fillna(train[col].median())

    if col in test.columns:
        test[col] = test[col].fillna(test[col].median())

# Categorical columns
cat_cols = train.select_dtypes(include=['object']).columns

for col in cat_cols:
    train[col] = train[col].fillna(train[col].mode()[0])

    if col in test.columns:
        test[col] = test[col].fillna(train[col].mode()[0])

print("Missing values handled!")

# ==========================
# 4. Encode Categorical Data
# ==========================

label_encoders = {}

for col in cat_cols:
    le = LabelEncoder()

    if col in test.columns:
        combined = pd.concat([train[col].astype(str), test[col].astype(str)], axis=0)
        le.fit(combined)
    else:
        le.fit(train[col].astype(str))

    train[col] = le.transform(train[col].astype(str))

    if col in test.columns:
        test[col] = le.transform(test[col].astype(str))

    label_encoders[col] = le

print("Categorical columns encoded!")

# ==========================
# 5. Select Target Column
# ==========================

target_column = "label"     # CHANGE THIS

X_train = train.drop(columns=[target_column])
y_train = train[target_column]

X_test = test.drop(columns=[target_column])
y_test = test[target_column]

# ==========================
# 6. Feature Scaling
# ==========================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Scaling completed!")

# ==========================
# 7. Save Cleaned Files
# ==========================

pd.DataFrame(X_train_scaled).to_csv(
    "cleaned_training.csv",
    index=False
)

pd.DataFrame(X_test_scaled).to_csv(
    "cleaned_testing.csv",
    index=False
)
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("UNSW_NB15_training-set.csv")

counts = df['label'].value_counts()

plt.figure(figsize=(6,4))
plt.bar(['Normal','Attack'],
        [counts[0], counts[1]])

plt.title("Normal vs Attack Traffic")
plt.xlabel("Class")
plt.ylabel("Number of Records")
plt.show()

print("Preprocessing Complete!")
print("Cleaned files saved.")