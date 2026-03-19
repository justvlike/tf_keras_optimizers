import tensorflow as tf
import numpy as np

x = np.linspace(-2, 2, 200).reshape(-1, 1)
y = x ** 2

model = tf.keras.Sequential([tf.keras.layers.Dense(16, activation='relu'), tf.keras.layers.Dense(1)])

optimizer = tf.keras.optimizers.SGD(learning_rate=0.1)

for epoch in range(15):
    with tf.GradientTape() as tape:
        y_pred = model(x)
        loss = tf.reduce_mean((y - y_pred) ** 2)

    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))

    print(f"epoch {epoch + 1}, loss = {loss.numpy():.6f}")

test_x = np.array([[-1.5], [0.0], [1.5]])
print("pred:", model(test_x).numpy().flatten())
print("true:", (test_x.flatten() ** 2))