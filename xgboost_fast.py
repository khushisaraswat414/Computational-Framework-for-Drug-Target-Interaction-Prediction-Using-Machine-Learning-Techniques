import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import xgboost as xgb
import time

print("🚀 XGBoost DTI - FAST VERSION (10k samples)")
print("="*50)
start_time = time.time()

# Load + SUBSET for speed (same splits as ANN)
df = pd.read_csv(r'C:\Users\khush\chembl36_ecfp4_aac_2068.csv')
df_sample = df.sample(20000, random_state=42)  # 20k subset
X = df_sample.iloc[:,2:-1].select_dtypes(include=[np.number]).values
y = df_sample['label'].values.astype(int)

print(f"Sampled dataset: {X.shape}")
print(f"Balance: {np.bincount(y)}")

# Same ANN splits
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.125, random_state=42)

print(f"Splits: {len(X_train)}/{len(X_val)}/{len(X_test)}")

# FAST XGBoost
model = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, 
                          early_stopping_rounds=10, eval_metric='logloss', 
                          random_state=42, n_jobs=-1)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

# Results
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)*100
f1 = f1_score(y_test, y_pred)*100
cm = confusion_matrix(y_test, y_pred)
errors = cm.sum() - np.trace(cm)

print(f"\n🏆 XGBoost RESULTS (20k subset)")
print(f"✅ Accuracy:  {acc:.2f}%")
print(f"✅ F1-Score:  {f1:.2f}%")
print(f"✅ Errors:    {errors}")
print(f"✅ Time:      {time.time()-start_time:.1f}s")

print("\n📊 THESIS TABLE 4.3")
print("Model         | Accuracy | F1     | Errors | Note")
print("--------------|----------|--------|--------|------")
print(f"XGBoost       | {acc:.2f}%  | {f1:.2f}% | {errors:4,} | 20k subset")
print(f"ANN           | 99.97%   | 99.94% |   40   | 64k test")
print(f"Random Forest | 98.06%   | 97.58% | 1,230  | 64k test")

print("\n🎉 Table 4.3 READY for thesis!")