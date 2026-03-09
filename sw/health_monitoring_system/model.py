# model.py

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

# Generate Sample Training Data
np.random.seed(42)

data_size = 500

heart_rate = np.random.randint(60, 140, data_size)
bp_systolic = np.random.randint(90, 180, data_size)
oxygen = np.random.randint(85, 100, data_size)
temperature = np.random.uniform(97, 103, data_size)

# Condition: 0 = Normal, 1 = Critical
condition = (
    (heart_rate > 120) |
    (bp_systolic > 160) |
    (oxygen < 90) |
    (temperature > 101)
).astype(int)

df = pd.DataFrame({
    'heart_rate': heart_rate,
    'bp_systolic': bp_systolic,
    'oxygen': oxygen,
    'temperature': temperature,
    'condition': condition
})

X = df[['heart_rate', 'bp_systolic', 'oxygen', 'temperature']]
y = df['condition']

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, 'health_model.pkl')

print("Model trained and saved successfully!")