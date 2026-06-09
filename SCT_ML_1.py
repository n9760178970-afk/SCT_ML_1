import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")
print(train_data.head())
print(train_data.columns)
train_data = train_data.fillna(train_data.mean(numeric_only=True))
test_data = test_data.fillna(test_data.mean(numeric_only=True))
features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']

X = train_data[features]
y = train_data['SalePrice']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))

print("MAE:", mean_absolute_error(y_test, y_pred))
X_final_test = test_data[features]

final_predictions = model.predict(X_final_test)
submission = pd.DataFrame({
    'Id': test_data['Id'],
    'SalePrice': final_predictions
})

submission.to_csv("submission.csv", index=False)

print("Submission file created!")