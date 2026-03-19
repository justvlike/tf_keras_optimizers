import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-3, 3, 201).reshape(-1,1)
y = np.sin(x)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='gelu', input_shape=(1,)),
    tf.keras.layers.Dense(64, activation='gelu'),
    tf.keras.layers.Dense(1)
])

optimizer = tf.keras.optimizers.SGD(learning_rate=0.05, momentum=0.9, nesterov=True, loss_scale_factor=100)
model.compile(optimizer=optimizer, loss='mse')

plot_x = np.linspace(-3, 3, 201).reshape(-1,1)
predictions_per_epoch = []

class SavePredictions(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch):
        y_pred = self.model.predict(plot_x, verbose=0)
        if epoch % 2 == 0:
            predictions_per_epoch.append((epoch+1, y_pred.flatten()))

model.fit(x, y, epochs=10, verbose=1, callbacks=[SavePredictions()])

plt.figure(figsize=(8,5))
plt.plot(plot_x, y, 'k--', label='y = sin(x)')

for epoch, y_pred in predictions_per_epoch:
    plt.plot(plot_x, y_pred, color='C0', alpha=0.7, linewidth=0.5 + epoch/5, label=f"epoch {epoch}")

test_x = np.array([[-2], [0.0], [2]])
print("pred:", model.predict(test_x).flatten())
print("true:", (np.sin(test_x).flatten()))

plt.xlabel('x')
plt.ylabel('y')
plt.title('Approximation of sin(x) by the network over epochs')
plt.grid(True)
plt.legend()
plt.show()