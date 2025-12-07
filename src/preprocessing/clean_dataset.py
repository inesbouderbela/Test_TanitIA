"""
data_clean.py

Ce module contient les fonctions pour :
1. Nettoyer et anonymiser les données patient à partir d'un CSV brut.
2. Préparer les données pour le modèle de Machine Learning (normalisation, encodage, etc.).


"""

# -----------------------------
# Imports
# -----------------------------
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import joblib
# -----------------------------
# Fonction 1 : Nettoyage du CSV
# -----------------------------
def process_patients_csv(input_file: str, output_file: str):
    """
    Nettoie et anonymise le CSV des patients.

    Étapes principales :
    1. Charger le CSV.
    2. Anonymiser les IDs patients.
    3. Remplir les valeurs manquantes des colonnes numériques.
    4. Imputer les valeurs manquantes de AFC avec un Random Forest Regressor.
    5. Normaliser les valeurs de la colonne Protocol.
    6. S'assurer que les colonnes numériques sont bien numériques.
    7. Sauvegarder le CSV nettoyé.
    """
    # 1️⃣ Charger le dataset
    df = pd.read_csv(input_file)

    # 2️⃣ Anonymiser les IDs patients
    unique_names = df['patient_id'].unique()
    id_mapping = {name: f"25{1000 + i}" for i, name in enumerate(unique_names)}
    df['patient_id'] = df['patient_id'].map(id_mapping)
    print("Patient IDs anonymized. Sample:")
    print(df['patient_id'].head())

    # 3️⃣ Remplir les valeurs manquantes des colonnes numériques par la médiane
    numeric_cols = ['Age', 'AMH', 'n_Follicles', 'E2_day5']
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    # 4️⃣ Imputer les valeurs manquantes de AFC avec Random Forest
    df_known = df[df['AFC'].notnull()]
    df_missing = df[df['AFC'].isnull()]
    features = ['Age', 'AMH', 'n_Follicles']

    if not df_missing.empty:
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(df_known[features], df_known['AFC'])
        joblib.dump(rf, r"E:\test_tanitai\src\model\saved_models\rf_afc.pkl")
        df.loc[df['AFC'].isnull(), 'AFC'] = rf.predict(df_missing[features])


    # 5️⃣ Nettoyer et normaliser la colonne Protocol
    df['Protocol'] = df['Protocol'].str.lower()
    protocol_mapping = {
        'flex anta': 'flexible antagonist',
        'flexible antagonist': 'flexible antagonist',
        'flex antag': 'flexible antagonist',
        'flex antago': 'flexible antagonist',
        'fix antag': 'fixed antagonist',
        'fixed anta': 'fixed antagonist',
        'fixed antagonist': 'fixed antagonist',
        'agoni': 'agonist',
        'agonist': 'agonist'
    }
    df['Protocol'] = df['Protocol'].replace(protocol_mapping)
    print("Protocol values normalized:", df['Protocol'].unique())

    # 6️⃣ Assurer que les colonnes numériques sont bien de type numérique
    numeric_cols = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # 7️⃣ Sauvegarder le dataset nettoyé
    df.to_csv(output_file, index=False)
    print(f"Processed CSV saved to: {output_file}")


# -----------------------------
# Fonction 2 : Préparation pour le modèle
# -----------------------------
def preprocess_for_modeling(input_file: str, output_file: str):
    """
    Prépare les données pour le modèle ML.

    Étapes principales :
    1. Charger le CSV nettoyé.
    2. Normaliser les colonnes numériques avec Min-Max Scaling.
    3. Encoder les variables catégorielles (Protocol et Patient Response).
    4. Normaliser patient_id comme numérique.
    5. Sauvegarder le CSV prétraité.
    """
    # 1️⃣ Charger le dataset
    df = pd.read_csv(input_file)

    # 2️⃣ Normaliser les colonnes numériques
    numeric_cols = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC']
    scaler = MinMaxScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    joblib.dump(scaler, r"E:\test_tanitai\src\model\saved_models\scaler.pkl")
    

    # 3️⃣ Encoder les colonnes catégorielles
    # Protocol → One-hot encoding
    df = pd.get_dummies(df, columns=['Protocol'], prefix='Protocol')

    # Patient Response → Label encoding
    
    # 4️⃣ Normaliser patient_id comme numérique
    id_mapping = {name: 25000 + i for i, name in enumerate(df['patient_id'].unique())}
    df['patient_id'] = df['patient_id'].map(id_mapping)

    # 5️⃣ Sauvegarder le dataset prétraité
    print("Preprocessed dataset sample:")
    print(df.head())
    df.to_csv(output_file, index=False)
    print(f"Preprocessed CSV saved to: {output_file}")


# -----------------------------
# Exemple d'utilisation
# -----------------------------

import pandas as pd
import joblib
import os
def clean_new_patient_data(df, scaler_file, encoder_file):
    input_csv = r"E:\test_tanitai\data\processed\patients_+_row.csv"
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ACH_PATH = os.path.join(BASE_DIR, "model", "saved_models", "rf_afc.pkl")
    SCALER_PATH = os.path.join(BASE_DIR, "model", "saved_models", "scaler.pkl")
    dataset = pd.read_csv(input_csv)
    df = df.replace(["", " ", "  ", None], pd.NA)

    """
    Preprocess a DataFrame of new patient(s) like the training preprocessing.

    Args:
        df (pd.DataFrame): new patient data
        scaler_file (str): path to saved MinMaxScaler
        encoder_file (str): path to saved LabelEncoder

    Returns:
        pd.DataFrame: processed data ready for model prediction
    """
    # ---------------------------
    # Numeric columns
    # ---------------------------
    numeric_cols = ['Age', 'AMH', 'n_Follicles', 'E2_day5']
    for col in numeric_cols:
        df[col] = df[col].fillna(dataset[col].median())

    if df['AFC'].isnull().any():
        rf_afc = joblib.load(ACH_PATH)
        features = ['Age', 'AMH', 'n_Follicles']
        df.loc[df['AFC'].isnull(), 'AFC'] = rf_afc.predict(df[features])

    # ---------------------------
    # Normalize Protocol text
    # ---------------------------
    protocol_mapping = {
        'flex anta': 'flexible antagonist',
        'flexible antagonist': 'flexible antagonist',
        'flex antag': 'flexible antagonist',
        'flex antago': 'flexible antagonist',
        'fix antag': 'fixed antagonist',
        'fixed anta': 'fixed antagonist',
        'fixed antagonist': 'fixed antagonist',
        'agoni': 'agonist',
        'agonist': 'agonist'
    }
    df['Protocol'] = df['Protocol'].str.lower().replace(protocol_mapping)

    # ---------------------------
    # Load scaler and normalize numeric columns
    # ---------------------------
    numeric_cols = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC']
    

    scaler = joblib.load(SCALER_PATH)
    df[numeric_cols] = scaler.transform(df[numeric_cols])

    # ---------------------------
    # One-hot encode Protocol and ensure all expected columns exist
    # ---------------------------
    protocol_cols = ['Protocol_agonist', 'Protocol_fixed antagonist', 'Protocol_flexible antagonist']
    df = pd.get_dummies(df, columns=['Protocol'], prefix='Protocol')
    features = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC']
    expected_cols = numeric_cols + ['Protocol_agonist', 'Protocol_fixed antagonist', 'Protocol_flexible antagonist']
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0

    # Reorder columns to match the model's training
    df = df[features]

    # ---------------------------
    # Encode Patient Response if exists
    # ---------------------------
   

    # ---------------------------
    # Make patient_id numeric
    # ---------------------------
    
    return df
input_csv = r"E:\test_tanitai\data\processed\patients_+_row.csv"

patients_cleaned = r"E:\test_tanitai\data\processed\patients_cleaned.csv"
processed_csv= r"E:\test_tanitai\data\processed\processed.csv"
process_patients_csv(input_csv, patients_cleaned)
preprocess_for_modeling(patients_cleaned, processed_csv)