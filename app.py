from sklearn.linear_model import LinearRegression
import numpy as np

# Study hours
X = np.array([[1], [2], [3], [4], [5]])

# Marks
y = np.array([35, 45, 55, 65, 75])

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict marks for 6 hours study
prediction = model.predict([[6]])

print("Predicted Marks:", prediction[0])