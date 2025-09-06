import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from num2words import num2words

# ------------------- LOAD & PREPARE DATA -------------------
df = pd.read_csv('Housing.csv')

list1 = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
df[list1] = df[list1].replace({'yes': 1, 'no': 0})

df['furnishingstatus'] = df['furnishingstatus'].replace({
    'furnished': 1, 
    'semi-furnished': 2, 
    'unfurnished': 3
})

scaler = StandardScaler()
list2 = ['price', 'area']
df[list2] = scaler.fit_transform(df[list2])

X = df.drop("price", axis=1)
y = df["price"]

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
lr = LinearRegression()
lr.fit(x_train, y_train)
y_pred = lr.predict(x_test)
accuracy = r2_score(y_test, y_pred) * 100

# ------------------- STREAMLIT UI -------------------
st.set_page_config(page_title="House Price Predictor", page_icon="🏡", layout="wide")

# ---------- Custom CSS for Black & Gold Theme ----------
st.markdown(
    """
    <style>
    body {
        background-color: #1c1c1c;
        color: #FFD700;
        font-family: 'Trebuchet MS', sans-serif;
    }
    .stButton>button {
        background-color: #FFD700;
        color: #1c1c1c;
        font-weight: bold;
        border-radius: 10px;
        padding: 0.6em 1em;
        margin-top: 10px;
    }
    .stTextInput>div>div>input {
        background-color: #333333;
        color: #FFD700;
        border: 1px solid #FFD700;
    }
    .stSelectbox>div>div>div>select {
        background-color: #333333;
        color: #FFD700;
        border: 1px solid #FFD700;
    }
    </style>
    """, unsafe_allow_html=True
)

# ---------- Header ----------
st.markdown("<h1 style='text-align: center; color:#FFD700;'>  House Price Prediction</h1>", unsafe_allow_html=True)
st.markdown(f"<h4 style='text-align: center; color:#FFD700;'>Model Accuracy: {accuracy:.2f}%</h4>", unsafe_allow_html=True)
st.markdown("<hr style='border:1px solid #FFD700'>", unsafe_allow_html=True)

# ---------- Input Form ----------
with st.form("house_form"):
    st.markdown("<h3 style='color:#FFD700;'>Enter House Details:</h3>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        area_input = st.number_input("Area (sq. ft)", min_value=500, max_value=10000, value=2000)
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=5, value=2)
    with col2:
        stories = st.number_input("Stories", min_value=1, max_value=4, value=2)
        parking = st.number_input("Parking Spots", min_value=0, max_value=5, value=1)
        mainroad = st.selectbox("Main Road Access", [0,1])
    with col3:
        guestroom = st.selectbox("Guestroom", [0,1])
        basement = st.selectbox("Basement", [0,1])
        hotwaterheating = st.selectbox("Hot Water Heating", [0,1])
        airconditioning = st.selectbox("Air Conditioning", [0,1])
        prefarea = st.selectbox("Preferred Area", [0,1])
        furnishingstatus = st.selectbox("Furnishing Status", [1,2,3], format_func=lambda x: {1:'Furnished',2:'Semi-Furnished',3:'Unfurnished'}[x])
    
    submitted = st.form_submit_button("Predict Price 💰")

# ---------- Prediction ----------
if submitted:
    scaled_area = scaler.transform([[0, area_input]])[0][1]
    
    input_data = [[
        scaled_area, bedrooms, bathrooms, stories, mainroad, guestroom, basement,
        hotwaterheating, airconditioning, parking, prefarea, furnishingstatus
    ]]
    
    scaled_pred = lr.predict(input_data)[0]
    original_price = scaler.inverse_transform([[scaled_pred, 0]])[0][0]
    price_in_words = num2words(int(original_price), lang='en_IN').title() + " Rupees"
    
    st.markdown("<h3 style='color:#FFD700;'>🏠 Predicted House Price:</h3>", unsafe_allow_html=True)
    st.success(f"₹ {original_price:,.2f}")
    st.info(f"In Words: {price_in_words}")
