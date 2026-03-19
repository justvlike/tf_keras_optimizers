import tensorflow as tf
import numpy as np

x = np.linspace(-2, 2, 200)
y = x ** 2

model = tf.keras.Sequential([
    tf.keras.layers.Dense(16, activation='sigmoid', input_shape=(1,)),
    tf.keras.layers.Dense(1)])

model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.1), loss='mse')

model.fit(x, y, epochs=15, verbose=1)

test_x = np.array([[-1.5], [0.0], [1.5]])
print("pred:", model.predict(test_x).flatten())
print("true:", (test_x.flatten() ** 2))