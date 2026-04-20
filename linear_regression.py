import numpy as np
import matplotlib.pyplot as plt
# Simple dataset
X = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 5])
m = 0   # slope
b = 0   # intercept

learning_rate = 0.01
epochs = 1000
def predict(X, m, b):
    return m * X + b
def loss(y, y_pred):
    return np.mean((y - y_pred) ** 2)
n = len(X)

losses = []

for i in range(epochs):
    y_pred = predict(X, m, b)
    
    # calculate gradients
    dm = (-2/n) * np.sum(X * (y - y_pred))
    db = (-2/n) * np.sum(y - y_pred)
    
    # update parameters
    m = m - learning_rate * dm
    b = b - learning_rate * db
    
    # store loss
    losses.append(loss(y, y_pred))
    
    if i % 100 == 0:
        print(f"Epoch {i}, Loss: {loss(y, y_pred)}")
        print("Final slope (m):", m)
print("Final intercept (b):", b)
plt.scatter(X, y, color='blue')
plt.plot(X, predict(X, m, b), color='red')
plt.title("Linear Regression Fit")
plt.show()
plt.plot(losses)
plt.title("Loss over time")
plt.show()
from sklearn.linear_model import LinearRegression

X_reshaped = X.reshape(-1, 1)

model = LinearRegression()
model.fit(X_reshaped, y)

print("Sklearn slope:", model.coef_[0])
print("Sklearn intercept:", model.intercept_)