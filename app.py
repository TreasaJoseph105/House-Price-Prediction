
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load trained model
model = joblib.load('house_price_model.pkl')

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction")
st.write("Enter the details of your house to estimate its selling price.")

# Load dataset for input options
df = pd.read_csv("train.csv")

# Handle missing categorical values
categorical_none = [
    'Alley', 'MasVnrType',
    'BsmtQual', 'BsmtCond', 'BsmtExposure',
    'BsmtFinType1', 'BsmtFinType2',
    'FireplaceQu',
    'GarageType', 'GarageFinish',
    'GarageQual', 'GarageCond',
    'PoolQC', 'Fence', 'MiscFeature'
]

for col in categorical_none:
    df[col] = df[col].fillna('None')

# Handle missing numerical values
df['MasVnrArea'] = df['MasVnrArea'].fillna(0)
df['GarageYrBlt'] = df['GarageYrBlt'].fillna(0)
df['LotFrontage'] = df['LotFrontage'].fillna(df['LotFrontage'].median())
df['Electrical'] = df['Electrical'].fillna(df['Electrical'].mode()[0])

# Select input features
X = df.drop(columns=['Id', 'SalePrice'])

categorical_cols = X.select_dtypes(include='object').columns
numerical_cols = X.select_dtypes(exclude='object').columns

st.write("Total input features:", len(X.columns))

# House input form
st.header("Enter House Details")

input_data = {}

with st.form("house_prediction_form"):

    for col in X.columns:

        if col in categorical_cols:
            options = sorted(X[col].dropna().unique().tolist())

            input_data[col] = st.selectbox(
                col,
                options
            )

        else:
            input_data[col] = st.number_input(
                col,
                value=float(X[col].median())
            )

    submit = st.form_submit_button("Predict House Price")

# Prediction
if submit:

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)

    st.success("Prediction Completed!")

    st.subheader("Estimated House Price")

    st.write(f"${prediction[0]:,.2f}")
