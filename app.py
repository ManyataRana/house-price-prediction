import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Page Configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# 2. Title & Intro
st.title("🏠 House Price Prediction System")
st.write("End-to-End Machine Learning App using **Decision Tree Regression**")
st.divider()

# 3. Generate Realistic 80-Row Dataset (Reproducible)
np.random.seed(42)
n_samples = 80

area = np.random.randint(500, 3200, size=n_samples)
bedrooms = np.clip((area // 550) + np.random.randint(0, 2, size=n_samples), 1, 6)
age = np.random.randint(0, 25, size=n_samples)

# Realistic price formula (in Lakhs) + slight market variation
noise = np.random.normal(0, 4, size=n_samples)
price = (area * 0.045) + (bedrooms * 4.5) - (age * 0.6) + 10 + noise
price = np.round(np.maximum(price, 18), 2)  # Minimum price 18 Lakhs

df = pd.DataFrame({
    "Area": area,
    "Bedrooms": bedrooms,
    "Age": age,
    "Price": price
})

# 4. Sidebar - User Input & Model Settings
st.sidebar.header("🏡 Enter House Details")

input_area = st.sidebar.number_input("Area (sq ft)", min_value=300, max_value=10000, value=1400, step=50)
input_bedrooms = st.sidebar.slider("Number of Bedrooms", min_value=1, max_value=8, value=3)
input_age = st.sidebar.slider("House Age (Years)", min_value=0, max_value=50, value=5)

st.sidebar.divider()
max_depth = st.sidebar.slider("Decision Tree Max Depth", min_value=2, max_value=10, value=4)

# 5. Train-Test Split & Model Training
X = df[["Area", "Bedrooms", "Age"]]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
model.fit(X_train, y_train)

# Model Evaluation
y_pred_test = model.predict(X_test)
r2 = r2_score(y_test, y_pred_test)
mae = mean_absolute_error(y_test, y_pred_test)

# 6. Top KPI Metrics Row
col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Total Dataset Rows", f"{len(df)} Houses")
col_m2.metric("Model Accuracy (R² Score)", f"{r2 * 100:.1f}%")
col_m3.metric("Avg Error (MAE)", f"± ₹ {mae:.2f} Lakhs")

st.divider()

# 7. Prediction Section
st.subheader("💰 Predict Your House Price")
st.write(f"**Selected Specs:** {input_area} sq ft | {input_bedrooms} BHK | {input_age} Years Old")

if st.button("Predict House Price", type="primary"):
    new_house = pd.DataFrame(
        [[input_area, input_bedrooms, input_age]],
        columns=["Area", "Bedrooms", "Age"]
    )
    prediction = model.predict(new_house)[0]

    st.session_state["pred_area"] = input_area
    st.session_state["pred_price"] = prediction

    st.success(f"### Estimated Market Price: ₹ {prediction:.2f} Lakhs")
    st.balloons()

st.divider()

# 8. Visualizations (3 Charts)
st.subheader("📈 Visual Analysis & Model Insights")

g1, g2, g3 = st.columns(3)

# Graph 1: Area vs Price + Predicted Star
with g1:
    fig1, ax1 = plt.subplots(figsize=(5, 4))
    ax1.scatter(df["Area"], df["Price"], color="#4A90E2", alpha=0.7, label="Dataset Houses")

    if "pred_price" in st.session_state:
        ax1.scatter(
            st.session_state["pred_area"],
            st.session_state["pred_price"],
            color="red",
            marker="*",
            s=280,
            zorder=5,
            label="Your Prediction"
        )

    ax1.set_xlabel("Area (sq ft)")
    ax1.set_ylabel("Price (Lakhs)")
    ax1.set_title("Area vs House Price")
    ax1.legend()
    st.pyplot(fig1)

# Graph 2: Actual vs Predicted Prices (Test Data)
with g2:
    fig2, ax2 = plt.subplots(figsize=(5, 4))
    ax2.scatter(y_test, y_pred_test, color="#2ECC71", alpha=0.8)
    ax2.plot([y.min(), y.max()], [y.min(), y.max()], "r--", lw=2, label="Ideal Fit")
    ax2.set_xlabel("Actual Price (Lakhs)")
    ax2.set_ylabel("Predicted Price (Lakhs)")
    ax2.set_title("Actual vs Predicted (Test Set)")
    ax2.legend()
    st.pyplot(fig2)

# Graph 3: Feature Importance
with g3:
    fig3, ax3 = plt.subplots(figsize=(5, 4))
    features = ["Area", "Bedrooms", "Age"]
    importances = model.feature_importances_
    colors = ["#FF6B6B", "#4ECDC4", "#FFD166"]

    ax3.barh(features, importances, color=colors)
    ax3.set_xlabel("Importance Score")
    ax3.set_title("Feature Importance")
    st.pyplot(fig3)

st.divider()

# 9. Expandable Dataset Preview & CSV Download
with st.expander("📊 View Full Dataset & Download CSV"):
    st.dataframe(df, use_container_width=True)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Dataset as CSV",
        data=csv,
        file_name="house_price_dataset.csv",
        mime="text/csv"
    )

st.caption("Note: Synthetic educational dataset generated for ML practice. Predictions are not real estate valuations.")