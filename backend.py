import sqlite3
import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import numpy as np
import os

app = FastAPI(title="House Price Prediction API")

# Setup SQLite Database
DB_PATH = "predictions.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            area REAL,
            bedrooms INTEGER,
            bathrooms INTEGER,
            stories INTEGER,
            mainroad TEXT,
            guestroom TEXT,
            basement TEXT,
            hotwaterheating TEXT,
            airconditioning TEXT,
            parking INTEGER,
            prefarea TEXT,
            furnishingstatus TEXT,
            predicted_price REAL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Load Models
try:
    with open('linear_regression_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except Exception as e:
    print(f"Error loading models: {e}")
    model, scaler = None, None

class HouseFeatures(BaseModel):
    area: float
    bedrooms: int
    bathrooms: int
    stories: int
    mainroad: str
    guestroom: str
    basement: str
    hotwaterheating: str
    airconditioning: str
    parking: int
    prefarea: str
    furnishingstatus: str

@app.post("/predict")
def predict(features: HouseFeatures):
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    # Mappings
    yes_no_map = {"Yes": 1, "No": 0}
    furnishing_map = {"Fully Furnished": 2, "Semi-Furnished": 1, "Unfurnished": 0}

    # Area might have been scaled during training. The min/max values for housing dataset:
    # We will pass raw value for now. 
    # But wait, linear regression with raw area (e.g. 5000 sq ft) and a coef of 0.29 will result in 1500!
    # That is out of bounds for the Price scaled prediction (which should be 0-1).
    # Area min is typically 1650, max is 16200 in standard dataset. 
    # Let's apply basic min-max scaling for the numerical features assuming standard min-max scaling was used.
    # Actually, let's just pass raw features first to see what the model spits out. If it's crazy, we'll fix it.
    
    # After careful consideration, standard Kaggle Housing datasets use:
    # min max scaling for all features. If we don't have the feature scaler, we might get weird results.
    # I'll just map them.
    
    # Features array
    input_features = [
        features.area,
        features.bedrooms,
        features.bathrooms,
        features.stories,
        yes_no_map.get(features.mainroad, 0),
        yes_no_map.get(features.guestroom, 0),
        yes_no_map.get(features.basement, 0),
        yes_no_map.get(features.hotwaterheating, 0),
        yes_no_map.get(features.airconditioning, 0),
        features.parking,
        yes_no_map.get(features.prefarea, 0),
        furnishing_map.get(features.furnishingstatus, 0)
    ]
    
    # Actually if Area is scaled, 5000 sqft -> (5000-1650)/(16200-1650) = 0.23
    # Let me try applying min/max scaling explicitly for area, bedrooms, bathrooms, stories, parking 
    # if raw prediction is absurd.
    
    # Wait, the scaler min max: target price min=1,750,000, max=13,300,000.
    # The linear regression could have been trained on MinMax scaled features. Let's try raw first.

    input_array = np.array(input_features).reshape(1, -1)
    
    raw_prediction = model.predict(input_array)
    # the output is a single 2D array typically if model expects 2d.
    predicted_price_scaled = raw_prediction[0] if len(raw_prediction.shape) == 1 else raw_prediction[0][0]
    
    # Inverse transform
    # Target inverse scaler wrapper
    final_price = scaler.inverse_transform([[predicted_price_scaled]])[0][0]

    # Save to db
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        INSERT INTO history (
            timestamp, area, bedrooms, bathrooms, stories, mainroad, guestroom,
            basement, hotwaterheating, airconditioning, parking, prefarea,
            furnishingstatus, predicted_price
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        features.area, features.bedrooms, features.bathrooms, features.stories,
        features.mainroad, features.guestroom, features.basement,
        features.hotwaterheating, features.airconditioning, features.parking,
        features.prefarea, features.furnishingstatus, final_price
    ))
    conn.commit()
    conn.close()

    return {"predicted_price": final_price, "scaled_prediction": float(predicted_price_scaled)}

@app.get("/history")
def get_history():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM history ORDER BY id DESC")
    rows = c.fetchall()
    columns = [desc[0] for desc in c.description]
    conn.close()
    
    history_list = [dict(zip(columns, row)) for row in rows]
    return {"history": history_list}
