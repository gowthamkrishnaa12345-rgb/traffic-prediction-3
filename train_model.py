import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Sample dataset
data = {
    'hour': [8, 9, 17, 18, 22, 14, 7, 19],
    'day': [1, 1, 1, 1, 0, 0, 1, 0],
    'weather': [0, 1, 0, 1, 0, 1, 0, 1],
    'traffic': [2, 2, 2, 2, 0, 1, 1, 2]
}

df = pd.DataFrame(data)

X = df[['hour', 'day', 'weather']]
y = df['traffic']

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, 'model/traffic_model.pkl')

print("Model trained and saved!")