import numpy as np

def gradient_descent(X, y, m, b, alpha, epochs=50):
    m_hist, b_hist = [], []
    n = len(X)

    for _ in range(epochs):
        y_pred = m * X + b

        dm = (-2/n) * np.sum(X * (y - y_pred))
        db = (-2/n) * np.sum(y - y_pred)

        m -= alpha * dm
        b -= alpha * db

        m_hist.append(m)
        b_hist.append(b)

    return m, b, m_hist, b_hist


def loss_curve(X, y, alpha):
    m, b = 0, 0
    losses = []

    for _ in range(50):
        y_pred = m * X + b
        loss = np.mean((y - y_pred) ** 2)
        losses.append(loss)

        dm = (-2/len(X)) * np.sum(X * (y - y_pred))
        db = (-2/len(X)) * np.sum(y - y_pred)

        m -= alpha * dm
        b -= alpha * db

    return losses