import streamlit as st
from components.data import generate_data
from components.plot import plot_data_line
from components.loss import compute_mse, plot_residuals
from components.gradient import gradient_descent, loss_curve

st.set_page_config(layout="wide")

st.title("Linear Regression Learning Visualizer")

# Sidebar
st.sidebar.header("Controls")

m = st.sidebar.slider("Slope (m)", -5.0, 5.0, 1.0, 0.1)
b = st.sidebar.slider("Intercept (b)", -10.0, 10.0, 0.0, 0.1)
alpha = st.sidebar.slider("Learning Rate", 0.001, 1.0, 0.01)
noise = st.sidebar.slider("Noise", 0.0, 10.0, 1.0)
outliers = st.sidebar.checkbox("Add Outliers")
run_gd = st.sidebar.checkbox("Run Gradient Descent")

# Data
X, y = generate_data(noise=noise, outliers=outliers)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Line Fit",
    "Error",
    "Gradient Descent",
    "Learning Rate"
])

# -----------------------
# TAB 1: LINE FIT
# -----------------------
with tab1:
    st.subheader("Data & Line Fit")
    fig = plot_data_line(X, y, m, b)
    st.pyplot(fig)

# -----------------------
# TAB 2: ERROR
# -----------------------
with tab2:
    st.subheader("Error Visualization")
    mse = compute_mse(X, y, m, b)
    st.write(f"### MSE: {mse:.3f}")
    fig = plot_residuals(X, y, m, b)
    st.pyplot(fig)

# -----------------------
# TAB 3: GRADIENT DESCENT
# -----------------------
with tab3:
    st.subheader("Gradient Descent")

    if run_gd:
        m_opt, b_opt, m_hist, b_hist = gradient_descent(X, y, m, b, alpha)

        st.write(f"Optimized m: {m_opt:.2f}")
        st.write(f"Optimized b: {b_opt:.2f}")

        fig = plot_data_line(X, y, m_opt, b_opt)
        st.pyplot(fig)

# -----------------------
# TAB 4: LEARNING RATE
# -----------------------
with tab4:
    st.subheader("Learning Rate Effect")
    losses = loss_curve(X, y, alpha)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot(losses)
    ax.set_title("Loss vs Iterations")
    st.pyplot(fig)