import keras
from keras import layers, models

# 1. Descargar dataset MNIST (imágenes de 28x28 en escala de grises)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalizar píxeles (de 0-255 a 0-1) y agregar el canal de color (1 = blanco y negro)
x_train = x_train.reshape(-1, 28, 28, 1) / 255.0
x_test = x_test.reshape(-1, 28, 28, 1) / 255.0

# 2. Arquitectura de la CNN
modelo = models.Sequential([
    layers.Conv2D(16, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')  # 10 clases: dígitos del 0 al 9
])

modelo.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 3. Entrenamiento (3 épocas bastan para ~98% de precisión)
modelo.fit(x_train, y_train, epochs=3, validation_data=(x_test, y_test))

# 4. Guardar el modelo
modelo.save("modelo_numeros.keras")
print("¡Modelo guardado con éxito!")
