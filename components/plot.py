import matplotlib.pyplot as plt

def plot_data_line(X, y, m, b):
    y_pred = m * X + b

    fig, ax = plt.subplots()
    ax.scatter(X, y)
    ax.plot(X, y_pred)

    ax.set_title("Data + Regression Line")
    return fig