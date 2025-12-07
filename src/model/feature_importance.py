"""
feature_importance.py

Évaluer l'importance des features pour prédire 'Patient Response'
à l'aide d'un Random Forest Classifier.

Auteur : [Ton Nom]
Date : [Date]
"""

# -----------------------------
# Imports
# -----------------------------
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Fonction principale
# -----------------------------
def compute_feature_importance_onehot(input_file: str):
    """
    Charge le CSV pré-traité avec les colonnes Protocol en one-hot,
    entraîne un Random Forest pour prédire 'Patient Response',
    et affiche les importances des features sous forme de tableau et graphique.
    """
    # Charger le dataset pré-traité
    df = pd.read_csv(input_file)
    
    # Définir les features à utiliser
    features = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC',
                'Protocol_agonist', 'Protocol_fixed antagonist', 'Protocol_flexible antagonist']
    X = df[features]
    
    # Encoder la variable cible
    le = LabelEncoder()
    y = le.fit_transform(df['Patient Response'])
    
    # ---------------------------
    # Entraîner le Random Forest
    # ---------------------------
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X, y)
    
    # ---------------------------
    # Calcul des importances
    # ---------------------------
    importances = rf.feature_importances_
    importance_df = pd.DataFrame({'Feature': features, 'Importance': importances})
    importance_df = importance_df.sort_values(by='Importance', ascending=False)
    
    print("=== Feature Importances ===")
    print(importance_df)

    # ---------------------------
    # Visualisation
    # ---------------------------
    plt.figure(figsize=(8,5))
    sns.barplot(x='Importance', y='Feature', data=importance_df, palette='viridis')
    plt.title('Feature Importances for Predicting Patient Response')
    plt.show()

# -----------------------------
# Exemple d'utilisation
# -----------------------------
if __name__ == "__main__":
    compute_feature_importance_onehot("/kaggle/working/patients.csv")
