import numpy as np

def generate_data(n=100, noise=1.0, outliers=False):
    X = np.linspace(0, 10, n)
    y = 2 * X + 3 + np.random.randn(n) * noise

    if outliers:
        X[:5] = np.random.uniform(0, 10, 5)
        y[:5] = np.random.uniform(-20, 40, 5)

    return X, y