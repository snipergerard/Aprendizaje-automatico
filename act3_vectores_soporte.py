#Gerardo Josue Rubio Calderon
#Actividad de la semana ay si ay si
#Maquina de vectores de soporte (SVM) sencillon

import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# 1. Cargar los datos
iris = datasets.load_iris()
X = iris.data
y = iris.target

# 2. Dividir el dataset (80% para entrenar, 20% para probar)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Escalar las características (Estandarización)
# Esto centra los datos en 0 y ajusta la varianza a 1, crucial para el hiperplano del SVM
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Inicializar y entrenar el modelo SVM
# kernel='linear' crea un hiperplano recto. Otros comunes son 'rbf' o 'poly'.
# C=1.0 es el parámetro de regularización (controla el margen de error permitido).
modelo_svm = SVC(kernel='linear', C=1.0)
modelo_svm.fit(X_train_scaled, y_train)

# 5. Realizar predicciones con los datos de prueba
predicciones = modelo_svm.predict(X_test_scaled)

# 6. Evaluar el rendimiento
precision = accuracy_score(y_test, predicciones)
print(f"Precisión del modelo: {precision * 100:.2f}%\n")

print("Reporte detallado de clasificación:")
print(classification_report(y_test, predicciones, target_names=iris.target_names))
