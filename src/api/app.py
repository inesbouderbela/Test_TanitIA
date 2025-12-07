from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import pandas as pd
import logging

from preprocessing.extract_pdf import extract_patient_data_without_result
from preprocessing.clean_dataset import clean_new_patient_data
from model.predict import predict_from_df

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "saved_models", "rf_k_G_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "model", "saved_models", "scaler.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "model", "saved_models", "label_encoder.pkl")

app = FastAPI(title="IVF Prediction API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = os.path.join(BASE_DIR, "uploaded_pdfs")
os.makedirs(UPLOAD_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api.app")
@app.post("/predict_form/")
async def predict_patient_form(form_data: dict):
    """
    Receives JSON patient data and returns predicted response.
    """
    try:
        # Convert JSON dict to DataFrame
        df_patient = pd.DataFrame([form_data])

        # Clean & prepare the data for prediction
        df_patient_cleaned = clean_new_patient_data(df_patient, SCALER_PATH, ENCODER_PATH)

        # Make prediction
        pred_label, probas, classes = predict_from_df(df_patient_cleaned, MODEL_PATH, SCALER_PATH, ENCODER_PATH)

        return JSONResponse({
            "patient_id": form_data.get("patient_id", ""),
            "predicted_response": pred_label,
            "probabilities": dict(zip(classes, [round(float(p), 3) for p in probas]))
        })

    except Exception as e:
        logger.exception("Exception occurred in /predict_form/")
        return JSONResponse({"error": str(e)}, status_code=500)
@app.post("/predict/")
async def predict_patient(pdf: UploadFile = File(...)):
    try:
        # Save uploaded PDF
        pdf_path = os.path.join(UPLOAD_DIR, pdf.filename)
        with open(pdf_path, "wb") as f:
            f.write(await pdf.read())
        logger.info(f"PDF saved to: {pdf_path}")

        # Extract patient data
        df_patient = extract_patient_data_without_result(pdf_path)

        # Clean & prepare the data for prediction
        df_patient_cleaned = clean_new_patient_data(df_patient, SCALER_PATH, ENCODER_PATH)

        # Make prediction
        pred_label, probas, classes = predict_from_df(df_patient_cleaned, MODEL_PATH, SCALER_PATH, ENCODER_PATH)

        return JSONResponse({
            "patient_id": df_patient['patient_id'][0],
            "predicted_response": pred_label,
            "probabilities": dict(zip(classes, [round(float(p), 3) for p in probas]))
        })

    except Exception as e:
        logger.exception("Exception occurred:")
        return JSONResponse({"error": str(e)}, status_code=500)
