
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

df = pd.read_csv("dataset.csv")

X = df.drop("price", axis=1)
y = df["price"]

model = LinearRegression()
model.fit(X, y)

st.title("Smart House Price Predictor")

cities = {"Rohtak":0,"Gurgaon":1,"Noida":2,"Faridabad":3}

area = st.number_input("Area (sq ft)",600,10000,1500)
bed = st.number_input("Bedrooms",1,10,3)
bath = st.number_input("Bathrooms",1,10,2)
floors = st.number_input("Floors",1,5,1)
age = st.number_input("House Age (years)",0,100,5)
area_rate = st.number_input("Price per sqft in that area (₹)",1000,20000,4000)
parking = st.selectbox("Parking Available",[0,1])
distance = st.number_input("Distance from City Center (km)",1,50,10)
city_name = st.selectbox("City",list(cities.keys()))

city_code = cities[city_name]

if st.button("Predict Price"):
    data = np.array([[area,bed,bath,floors,age,area_rate,parking,distance,city_code]])
    pred = model.predict(data)[0]
    st.success(f"Estimated House Price: ₹ {int(pred):,}")
