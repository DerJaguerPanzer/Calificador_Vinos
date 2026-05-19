# src/entrenamiento.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

def entrenar_modelos(data_path="WineQT.csv"):
    df = pd.read_csv(data_path)
    if 'Id' in df.columns:
        df = df.drop(columns=['Id'])
        
    # Clasificación binaria (Calidad >= 6 -> 1, sino -> 0)
    df['target'] = (df['quality'] >= 6).astype(int)
    X = df.drop(columns=['quality', 'target'])
    y = df['target']
    
    # Partición estratificada
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Guardar sets de prueba para usar en prueba.py de forma agnóstica
    os.makedirs("data_split", exist_ok=True)
    X_test.to_csv("data_split/X_test.csv", index=False)
    y_test.to_csv("data_split/y_test.csv", index=False)
    
    # Escalado de datos
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    
    # --- Modelo 1: Regresión Logística ---
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_train_scaled, y_train)
    # Evaluación local en el mismo set de entrenamiento escalado para métricas relativas
    X_test_scaled = scaler.transform(X_test)
    preds_lr = lr.predict(X_test_scaled)
    
    f1_lr = f1_score(y_test, preds_lr)
    
    # --- Modelo 2: Random Forest ---
    rf = RandomForestClassifier(random_state=42, n_estimators=100)
    rf.fit(X_train, y_train)
    preds_rf = rf.predict(X_test)
    
    f1_rf = f1_score(y_test, preds_rf)
    
    print("=========================================")
    print("PROCESO DE ENTRENAMIENTO Y EVALUACIÓN")
    print("=========================================")
    print(f"Métricas Regresión Logística -> F1-Score: {f1_lr:.4f}")
    print(f"Métricas Random Forest       -> F1-Score: {f1_rf:.4f}")
    
    # Guardar el ganador absoluto basado en F1
    if f1_rf > f1_lr:
        print("\n-> Ganador: Random Forest. Guardando modelo...")
        joblib.dump(rf, "models/best_model.pkl")
    else:
        print("\n-> Ganador: Regresión Logística. Guardando modelo...")
        joblib.dump(lr, "models/best_model.pkl")

if __name__ == "__main__":
    entrenar_modelos()