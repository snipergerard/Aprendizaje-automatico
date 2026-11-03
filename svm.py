import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.metrics import accuracy_score

# 1. Generar y dividir datos
X, y = make_classification(n_samples=100, n_features=2, n_redundant=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20)

# 2. Crear y entrenar el modelo SVM
modelo_svm = SVC(kernel='rbf')
modelo_svm.fit(X_train, y_train)

# 3. Calcular precisión
predicciones = modelo_svm.predict(X_test)
print(f"Precisión SVM: {accuracy_score(y_test, predicciones) * 100:.2f}%")

# --- 4. VISUALIZACIÓN GRÁFICA ---
plt.figure(figsize=(8, 6))
# Dibuja el fondo mostrando la línea recta que separa los datos
DecisionBoundaryDisplay.from_estimator(
    modelo_svm, X, response_method="predict", alpha=0.4, cmap=plt.cm.coolwarm, ax=plt.gca()
)
# Dibuja los puntos de datos reales
plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap=plt.cm.coolwarm)
plt.title("Clasificación con SVM (Frontera Lineal)")
plt.xlabel("Característica 1")
plt.ylabel("Característica 2")
plt.show()
