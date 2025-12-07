# src/model/compare.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

def compare_models(input_file: str, test_size=0.2, random_state=42):
    """
    Train and compare multiple models (Random Forest, Logistic Regression, Gradient Boosting)
    on preprocessed patient dataset. Returns accuracy, weighted F1, confusion matrix,
    and sample predicted probabilities.
    """
    # Load dataset
    df = pd.read_csv(input_file)
    features = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC']
    X = df[features]
    le = LabelEncoder()
    y = le.fit_transform(df['Patient Response'])
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Define models
    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=random_state),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=random_state, multi_class='multinomial'),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=200, random_state=random_state)
    }
    
    results = {}
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            "accuracy": acc,
            "f1_weighted": f1,
            "confusion_matrix": cm,
            "proba_sample": y_proba[:5]  # first 5 patients' probabilities
        }
    
    return results

# Example usage
if __name__ == "__main__":
    results = compare_models("/kaggle/working/patients.csv")
    for model_name, metrics in results.items():
        print(f"--- {model_name} ---")
        print(f"Accuracy: {metrics['accuracy']:.3f}")
        print(f"Weighted F1-score: {metrics['f1_weighted']:.3f}")
        print("Confusion Matrix:")
        print(metrics['confusion_matrix'])
        print("Sample probabilities for first 5 patients:")
        print(metrics['proba_sample'])
