import numpy as np

X = np.array([1, 2, 3])  # features
y = np.array([1, 2, 3])  # target

theta0 = 0
theta1 = 0
alpha = 0.1
m = len(X)

for epoch in range(10):  # 10 iterations
    predictions = theta0 + theta1 * X
    errors = y - predictions

    theta0 += alpha * (1 / m) * np.sum(errors)
    theta1 += alpha * (1 / m) * np.sum(errors * X)

    print(f"Iter {epoch + 1}: theta0={theta0:.4f}, theta1={theta1:.4f}")
