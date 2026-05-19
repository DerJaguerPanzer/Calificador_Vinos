# src/eda.py
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def ejecutar_eda(data_path="WineQT.csv"):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"No se encontró el archivo {data_path} en la raíz del proyecto.")
    
    df = pd.read_csv(data_path)
    
    # Limpieza inicial: Remover ID irrelevante
    if 'Id' in df.columns:
        df = df.drop(columns=['Id'])
        
    print("=========================================")
    # 1. Estadísticas descriptivas
    print("ESTADÍSTICAS DESCRIPTIVAS")
    print("=========================================")
    print(df.describe().T)
    print("\n")
    
    # Crear carpeta para guardar visualizaciones
    os.makedirs("outputs", exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    # 2. Visualización: Histogramas de Distribución
    df.hist(figsize=(12, 10), bins=20, edgecolor='black')
    plt.suptitle('Distribución de Características Numéricas', fontsize=16)
    plt.tight_layout()
    plt.savefig("outputs/distributions.png")
    plt.close()
    
    # 3. Visualización: Boxplots vs Quality
    plt.figure(figsize=(14, 8))
    for i, col in enumerate(df.columns[:-1]):
        plt.subplot(3, 4, i+1)
        sns.boxplot(data=df, y=col, x='quality', palette='coolwarm')
        plt.title(f'{col} vs Quality')
    plt.tight_layout()
    plt.savefig("outputs/boxplots.png")
    plt.close()
    
    # 4. Visualización: Matriz de Correlación
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Matriz de Correlación")
    plt.savefig("outputs/correlation_matrix.png")
    plt.close()
    
    print("-> EDA completado con éxito. Gráficas exportadas a la carpeta '/outputs'.")

if __name__ == "__main__":
    ejecutar_eda()