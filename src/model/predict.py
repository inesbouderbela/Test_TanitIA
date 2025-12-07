import pandas as pd
import joblib

# ---------------------------

# Fonction de prédiction

# ---------------------------

def predict_new_data(model_file: str, input_file: str):
    """
    Charge un modèle sauvegardé et prédit les classes pour un nouveau CSV.
    Retourne le DataFrame avec les prédictions.
    """
    model = joblib.load(model_file)
    df = pd.read_csv(input_file)
    features = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC']
    X = df[features]
    df['Prediction'] = model.predict(X)
    return df
# predict.py
import pandas as pd
import joblib

def predict_from_df(df_patient, model_file, scaler_file, encoder_file):
    """
    Prend un DataFrame d'un ou plusieurs patients et renvoie la prédiction.
    """
    # Charger modèle, scaler et encoder
    model = joblib.load(model_file)
    le_response = joblib.load(encoder_file)
 
   
    # Prédiction
    probas = model.predict_proba(df_patient)[0]
    pred_idx = probas.argmax()
    pred_label = le_response.inverse_transform([pred_idx])[0]

    return pred_label, probas, le_response.classes_