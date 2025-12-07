"""
model_probabilistic.py

Développement d'un modèle probabiliste pour prédire 'Patient Response'
avec Random Forest et explication des prédictions avec SHAP.


"""

# -----------------------------
# Imports
# -----------------------------
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import shap

# -----------------------------
# Fonction principale
# -----------------------------
def model_development_probabilistic(input_file: str, test_size=0.2, random_state=42):
    """
    Étape 4 — Développement du modèle :
    - Entraîne un Random Forest Classifier sur les données prétraitées
    - Fournit les probabilités de chaque classe pour chaque patient
    - Explique les prédictions avec SHAP
    """
    # Charger le dataset
    df = pd.read_csv(input_file)

    # ---------------------------
    # Sélection des features et target
    # ---------------------------
    features = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC']  # numeric features
    X = df[features]
    y = df['Patient Response']
    
    # Encoder la variable cible
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # ---------------------------
    # Séparation Train/Test
    # ---------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )

    # ---------------------------
    # Entraînement du Random Forest
    # ---------------------------
    rf = RandomForestClassifier(n_estimators=200, random_state=random_state)
    rf.fit(X_train, y_train)

    # ---------------------------
    # Prédiction probabiliste
    # ---------------------------
    y_proba = rf.predict_proba(X_test)

    # ---------------------------
    # Évaluation
    # ---------------------------
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    print(f"Accuracy on test set: {acc:.3f}")
    print("Confusion Matrix:")
    print(cm)

    # ---------------------------
    # Affichage des probabilités pour les 10 premiers patients
    # ---------------------------
    class_names = le.classes_
    for i, prob in enumerate(y_proba[:10]):
        prob_str = ", ".join([f"{class_names[j]}: {p*100:.1f}%" for j, p in enumerate(prob)])
        print(f"Patient {i+1}: {prob_str}")

    # ---------------------------
    # Explication SHAP
    # ---------------------------
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_test)
    
    # Résumé des effets pour toutes les features (première classe)
    shap.summary_plot(shap_values, X_test, feature_names=features, show=True)
    
    return rf, X_test, y_test, y_proba, le, shap_values


# -----------------------------
# Exemple d'utilisation
# -----------------------------
if __name__ == "__main__":
    rf_model, X_test, y_test, y_proba, le, shap_vals = model_development_probabilistic(
        "/kaggle/working/patients.csv"
    )
