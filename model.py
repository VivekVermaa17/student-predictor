import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load data
df = pd.read_csv('student-mat.csv', sep=';')

# Create pass/fail label (G3 >= 10 = pass)
df['pass'] = (df['G3'] >= 10).astype(int)

# Pick features (drop raw grades to avoid leakage)
features = ['studytime','failures','absences','Medu','Fedu',
            'famrel','freetime','goout','Dalc','Walc','health']
X = df[features]
y = df['pass']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train 3 models
models = {
    'Logistic Regression': LogisticRegression(),
    'Random Forest': RandomForestClassifier(n_estimators=100),
    'XGBoost': XGBClassifier(use_label_encoder=False,
                             eval_metric='logloss')
}
for name, model in models.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{name}: {acc:.2%}")

# Save the best model (XGBoost)
best_model = models['XGBoost']
with open('model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print("Model saved as model.pkl")
