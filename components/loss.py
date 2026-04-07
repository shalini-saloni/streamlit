import numpy as np
import matplotlib.pyplot as plt

def compute_mse(X, y, m, b):
    y_pred = m * X + b
    return np.mean((y - y_pred) ** 2)

def plot_residuals(X, y, m, b):
    y_pred = m * X + b

    fig, ax = plt.subplots()
    ax.scatter(X, y)
    ax.plot(X, y_pred)

    for i in range(len(X)):
        ax.plot([X[i], X[i]], [y[i], y_pred[i]])

    ax.set_title("Residuals")
    return fig