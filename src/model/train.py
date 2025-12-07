import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
import joblib
import os

def train_model(path_x_train: str, path_y_train: str, random_state=42):
    """
    Entraîne un Random Forest sur X_train et y_train.
    Sauvegarde le modèle et le LabelEncoder.
    """
    # Définir les chemins de sauvegarde
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_PATH = os.path.join(BASE_DIR, "model", "saved_models", "rf_k_G_model.pkl")
    LE_PATH = os.path.join(BASE_DIR, "model", "saved_models", "label_encoder.pkl")

    # Charger X_train et y_train
    X_train = pd.read_csv(path_x_train)
    y_train = pd.read_csv(path_y_train).squeeze()  # squeeze() pour convertir en Series

    # Encoder y_train
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)

    # Paramètres GridSearch
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 5, 10],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'class_weight': ['balanced']
    }

    rf = RandomForestClassifier(random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    grid_search = GridSearchCV(rf, param_grid, cv=cv, scoring='f1_weighted', n_jobs=-1)
    grid_search.fit(X_train, y_train_enc)

    best_rf = grid_search.best_estimator_

    # Sauvegarder le modèle et l'encodeur
    joblib.dump(best_rf, MODEL_PATH)
    joblib.dump(le, LE_PATH)

    print("Meilleurs paramètres trouvés:", grid_search.best_params_)
    return best_rf, le

# ---------------------------
# Exemple d'utilisation
# ---------------------------

model, le = train_model(
    r"E:\test_tanitai\data\processed\X_train.csv",
    r"E:\test_tanitai\data\processed\y_train.csv"
)
