"""
eda.py

Exploratory Data Analysis (EDA) sur le dataset patient pré-traité.

Auteur : [Ton Nom]
Date : [Date]
"""

# -----------------------------
# Imports
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Fonction principale EDA
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def perform_eda(input_file: str):
    """
    Perform Exploratory Data Analysis on the processed patient dataset.
    """
    # Load processed CSV
    df = pd.read_csv(input_file)
    
    # ---------------------------
    # 1. Histograms for numeric features
    # ---------------------------
    numeric_cols = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC']
    df[numeric_cols].hist(bins=20, figsize=(12,8), edgecolor='black')
    plt.suptitle("Distributions of Numeric Features")
    plt.show()
    
    # ---------------------------
    # 2. Countplot for target Patient Response
    # ---------------------------
    if df['Patient Response'].dtype == 'object':
        plt.figure(figsize=(6,4))
        sns.countplot(data=df, x='Patient Response', order=df['Patient Response'].value_counts().index)
        plt.title("Distribution of Patient Response")
        plt.show()
    else:
        # if already encoded as numeric
        plt.figure(figsize=(6,4))
        sns.countplot(data=df, x='Patient Response')
        plt.title("Distribution of Patient Response (Encoded)")
        plt.show()
    
    # ---------------------------
    # 3. Correlation heatmap
    # ---------------------------
    plt.figure(figsize=(8,6))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Matrix of Numeric Features")
    plt.show()
    
    # ---------------------------
    # 4. Investigate patterns
    # ---------------------------
    # AMH vs Patient Response
    plt.figure(figsize=(6,4))
    sns.boxplot(x='Patient Response', y='AMH', data=df)
    plt.title("AMH vs Patient Response")
    plt.show()
    
    # Cycle_number vs Patient Response
    plt.figure(figsize=(6,4))
    sns.boxplot(x='Patient Response', y='cycle_number', data=df)
    plt.title("Cycle Number vs Patient Response")
    plt.show()
    
    
    # n_Follicles vs Patient Response
    plt.figure(figsize=(6,4))
    sns.boxplot(x='Patient Response', y='n_Follicles', data=df)
    plt.title("Number of Follicles vs Patient Response")
    plt.show()

    # ---------------------------
    # 6️⃣ Protocol features vs Patient Response
    # ---------------------------
    protocol_cols = ['Protocol_agonist', 'Protocol_fixed antagonist', 'Protocol_flexible antagonist']
    
    for col in protocol_cols:
        plt.figure(figsize=(6,4))
        sns.countplot(data=df, x=col, hue='Patient Response')
        plt.title(f"{col} vs Patient Response")
        plt.show()

# Execute EDA
perform_eda("/kaggle/working/patients_processed.csv")
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

def compute_feature_importance_onehot(input_file: str):
    """
    Load preprocessed CSV with one-hot encoded Protocol columns,
    train a Random Forest classifier on Patient Response,
    and display feature importances as a table and bar plot.
    """
    # ---------------------------
    # Load dataset
    # ---------------------------
    df = pd.read_csv(input_file)
    
   
    features = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC',
                'Protocol_agonist', 'Protocol_fixed antagonist', 'Protocol_flexible antagonist']
    X = df[features]
    
    # ---------------------------
    # Encode target
    # ---------------------------
    le = LabelEncoder()
    y = le.fit_transform(df['Patient Response'])
    
    # ---------------------------
    # Train Random Forest Classifier
    # ---------------------------
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X, y)
    
    # ---------------------------
    # Feature importances
    # ---------------------------
    importances = rf.feature_importances_
    importance_df = pd.DataFrame({'Feature': features, 'Importance': importances})
    importance_df = importance_df.sort_values(by='Importance', ascending=False)
    
    print("=== Feature Importances ===")
    print(importance_df)

    # ---------------------------
    # Plot
    # ---------------------------
    plt.figure(figsize=(8,5))
    sns.barplot(x='Importance', y='Feature', data=importance_df, palette='viridis')
    plt.title('Feature Importances for Predicting Patient Response')
    plt.show()
    


compute_feature_importance_onehot("/kaggle/working/patients.csv")
# -----------------------------
# Exemple d'utilisation
# -----------------------------
if __name__ == "__main__":
    perform_eda("/kaggle/working/patients.csv")
