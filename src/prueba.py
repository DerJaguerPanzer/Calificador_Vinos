# src/prueba.py
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib

def evaluar_modelo():
    # Rutas críticas de carga
    model_path = "models/best_model.pkl"
    scaler_path = "models/scaler.pkl"
    X_test_path = "data_split/X_test.csv"
    y_test_path = "data_split/y_test.csv"
    
    if not (os.path.exists(model_path) and os.path.exists(X_test_path)):
        raise FileNotFoundError("Faltan artefactos de prueba o el modelo entrenado. Ejecuta primero 'entrenamiento.py'.")
        
    # Cargar set de prueba y modelos
    X_test = pd.read_csv(X_test_path)
    y_test = pd.read_csv(y_test_path).values.ravel()
    model = joblib.load(model_path)
    
    # Ajuste dinámico de la entrada si el modelo guardado requiere datos escalados
    if isinstance(model, RandomForestClassifier):
        preds = model.predict(X_test)
    else:
        scaler = joblib.load(scaler_path)
        X_test_scaled = scaler.transform(X_test)
        preds = model.predict(X_test_scaled)
        
    # Cálculo formal de métricas finales
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)
    
    print("=========================================")
    print("REPORTE FINAL DE PRUEBAS (TEST SET)")
    print("=========================================")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}\n")
    
    print("Matriz de Confusión:")
    print(cm)
    print("\nReporte Detallado por Clases:")
    print(classification_report(y_test, preds))

if __name__ == "__main__":
    evaluar_modelo()