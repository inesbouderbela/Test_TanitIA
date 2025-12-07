import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.calibration import calibration_curve
def evaluate_model(model, le, path_x_test: str, path_y_test: str):
    """
    Évalue un modèle Random Forest sur un jeu de test séparé.
    Affiche Accuracy, F1, Precision/Recall par classe et la matrice de confusion.
    Trace aussi les courbes de calibration.
    """
    # Charger X_test et y_test
    X_test = pd.read_csv(path_x_test)
    y_test = pd.read_csv(path_y_test).squeeze()  # convertir en Series

    # Encoder y_test avec le LabelEncoder utilisé pour le training
    y_test_enc = le.transform(y_test)
    class_names = le.classes_

    # Prédictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    # Métriques
    acc = accuracy_score(y_test_enc, y_pred)
    f1 = f1_score(y_test_enc, y_pred, average='weighted')
    precision = precision_score(y_test_enc, y_pred, average=None)
    recall = recall_score(y_test_enc, y_pred, average=None)
    cm = confusion_matrix(y_test_enc, y_pred)

    print(f"Accuracy: {acc:.3f}")
    print(f"Weighted F1-score: {f1:.3f}")
    print("Precision par classe:")
    for i, name in enumerate(class_names):
        print(f"  {name}: {precision[i]:.3f}")
    print("Recall par classe:")
    for i, name in enumerate(class_names):
        print(f"  {name}: {recall[i]:.3f}")
    print("Confusion Matrix:")
    print(cm)

    # Courbes de calibration
    plt.figure(figsize=(6,4))
    for class_idx in range(y_proba.shape[1]):
        prob_true, prob_pred = calibration_curve(
            (y_test_enc == class_idx).astype(int),
            y_proba[:, class_idx],
            n_bins=10
        )
        plt.plot(prob_pred, prob_true, marker='o', label=f'{class_names[class_idx]}')
    plt.plot([0,1],[0,1], linestyle='--', color='gray')
    plt.xlabel('Predicted Probability')
    plt.ylabel('True Probability')
    plt.title('Calibration Curves')
    plt.legend()
    plt.show()


# ---------------------------
# Exemple d'utilisation
# ---------------------------

if __name__ == "__main__":
    model = joblib.load(r"E:\test_tanitai\src\model\saved_models\rf_k_G_model.pkl")
    le = joblib.load(r"E:\test_tanitai\src\model\saved_models\label_encoder.pkl")

    evaluate_model(
        model,
        le,
        r"E:\test_tanitai\data\processed\X_test.csv",
        r"E:\test_tanitai\data\processed\y_test.csv"
    )
