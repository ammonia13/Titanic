import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

train_data = pd.read_csv(r"C:\Users\price\Downloads\titanic\train.csv")


train_data["HasCabin"] = train_data["Cabin"].notna().astype(int)
train_data = train_data.drop(columns=["Cabin"])

train_data["Embarked"] = train_data["Embarked"].fillna(train_data["Embarked"].mode()[0])

train_data["Fare"] = train_data["Fare"].fillna(train_data["Fare"].median())

train_data["Age"] = train_data.groupby(["Sex", "Pclass"])["Age"].transform(
    lambda s: s.fillna(s.median())
)

train_data = train_data.drop(columns=["PassengerId", "Ticket", "Name"], errors="ignore")


X = train_data.drop(columns=["Survived"])
y = train_data["Survived"]

X = pd.get_dummies(X, drop_first=True)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=41, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)


log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)

preds = log_reg.predict(X_val)
probs = log_reg.predict_proba(X_val)[:, 1]

print("Accuracy:", accuracy_score(y_val, preds))
print("AUC:", roc_auc_score(y_val, probs))
print(classification_report(y_val, preds))