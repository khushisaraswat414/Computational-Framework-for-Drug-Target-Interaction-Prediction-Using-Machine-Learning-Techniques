import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Example synthetic data: Replace with real features
# Each row is a drug-target pair; columns are features
data = {
    'drug_feature1': [0.1, 0.4, 0.5, 0.2, 0.9],
    'drug_feature2': [1, 0, 1, 1, 0],
    'target_feature1': [0.3, 0.6, 0.7, 0.2, 0.8],
    'target_feature2': [1, 1, 0, 0, 1],
    'interaction': [1, 0, 1, 0, 1]  # 1 = interacts, 0 = does not interact
}

df = pd.DataFrame(data)

# Split features and label
X = df.drop('interaction', axis=1)
y = df['interaction']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))

# Predict new interaction (example new drug-target pair)
new_pair = np.array([[0.2, 1, 0.4, 1]])  # Replace with real features
prediction = model.predict(new_pair)
print("Predicted interaction:", prediction[0])


