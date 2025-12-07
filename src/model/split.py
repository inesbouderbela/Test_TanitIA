import pandas as pd
from sklearn.model_selection import train_test_split

# Load your preprocessed CSV
df = pd.read_csv(r"E:\test_tanitai\data\processed\processed.csv")

# Features and target
features = ['Age', 'AMH', 'n_Follicles', 'E2_day5', 'AFC']
target = 'Patient Response'



X = df[features]
y = df[target]

# Split 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Save each dataframe separately
X_train.to_csv(r"E:\test_tanitai\data\processed\X_train.csv", index=False)
y_train.to_csv(r"E:\test_tanitai\data\processed\y_train.csv", index=False)
X_test.to_csv(r"E:\test_tanitai\data\processed\X_test.csv", index=False)
y_test.to_csv(r"E:\test_tanitai\data\processed\y_test.csv", index=False)

print("4 fichiers train/test sauvegardés correctement.")
