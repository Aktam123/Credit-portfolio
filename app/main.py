from fastapi import FastAPI
import pickle
import numpy as np

app = FastAPI()

model = pickle.load(open("xgb_model.pkl", "rb"))

@app.get("/")
def home():
    return {"message": "Credit Risk API is running"}

@app.post("/predict")
def predict(data: dict):
    features = np.array(list(data.values())).reshape(1, -1)
    
    pred = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1]

    return {
        "prediction": int(pred),
        "risk_probability": float(prob)
    }
import pickle

pickle.dump(xgb_model, open("xgb_model.pkl", "wb"))
uvicorn app.main:app --reload





















