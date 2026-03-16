import utils
import preprocessing
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import json

app = FastAPI()

model = utils.deserialize_data("../models/xg_boost.pkl")

with open("../models/best_threshold.json", "r") as f:
    threshold = json.load(f)

ohe_cb_person_default_on_file = utils.deserialize_data("../models/ohe_default_on_file.pkl")
ohe_loan_grade = utils.deserialize_data("../models/ohe_loan_grade.pkl")
ohe_loan_intent = utils.deserialize_data("../models/ohe_loan_intent.pkl")
ohe_home_ownership = utils.deserialize_data("../models/ohe_home_ownership.pkl")

class Item(BaseModel):
    person_age: int
    person_income: int
    person_emp_length: float
    person_home_ownership: str
    loan_intent: str
    loan_grade: str
    loan_amnt: int
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int

# Define handlers.
@app.get("/")
def home():
    return {"message": "Hello, FastAPI up!"}

@app.post("/predict")
def predict(item: Item):
    data = pd.DataFrame([item.model_dump()])
    data = preprocessing.ohe_transform(data,"person_home_ownership","home_ownership",ohe_home_ownership)
    data = preprocessing.ohe_transform(data,"loan_intent","loan_intent",ohe_loan_intent)
    data = preprocessing.ohe_transform(data,"loan_grade","loan_grade",ohe_loan_grade)
    data = preprocessing.ohe_transform(data,"cb_person_default_on_file","default_onfile",ohe_cb_person_default_on_file)
    
    
    

    proba = float(model.predict_proba(data)[0][1])
    result = int(proba > threshold["thresholds"])  

    return {"proba": proba, "result": result}

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8080)