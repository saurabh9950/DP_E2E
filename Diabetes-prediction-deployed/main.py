from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import numpy as np
import joblib
import traceback

MODEL_PATH = "model.joblib"

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Load model at startup
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print("Could not load model:", e)

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    pregnancies: int = Form(...),
    glucose: float = Form(...),
    bloodpressure: float = Form(...),
    skinthickness: float = Form(0.0),
    insulin: float = Form(0.0),
    bmi: float = Form(...),
    dpf: float = Form(...),
    age: int = Form(...),
):
    if model is None:
        return templates.TemplateResponse(
            "index.html",
            {"request": request, "error": "Model not available. Train model first and place model.joblib in project root."}
        )
    try:
        # construct feature array in same order as training
        X = np.array([[pregnancies, glucose, bloodpressure, skinthickness, insulin, bmi, dpf, age]])
        pred = model.predict(X)
        prediction = int(pred[0])
        return templates.TemplateResponse("result.html", {"request": request, "prediction": prediction})
    except Exception as e:
        traceback.print_exc()
        return templates.TemplateResponse("index.html", {"request": request, "error": f"Error during prediction: {str(e)}"})
