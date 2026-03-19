import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

N = 500
x = np.random.uniform(-2,2,(N,3))
y1 = np.sin(5*x[:,0]) + np.cos(3*x[:,1]) + np.random.randn()
y2 = np.sin(4*x[:,1]) * np.cos(2*x[:,2]) + np.random.randn()
y = np.column_stack([y1, y2])

def create_model():
    return tf.keras.Sequential([
        tf.keras.layers.Dense(32, activation='relu', input_shape=(3,)),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(2)
    ])

optimizers = [
    tf.keras.optimizers.SGD(learning_rate=0.1),
    tf.keras.optimizers.SGD(learning_rate=0.1, momentum=0.9),
    tf.keras.optimizers.SGD(learning_rate=0.1, momentum=0.9, nesterov=True),
    tf.keras.optimizers.Adagrad(learning_rate=0.1),
    tf.keras.optimizers.RMSprop(learning_rate=0.01),
    tf.keras.optimizers.Adam(learning_rate=0.01),
    tf.keras.optimizers.AdamW(learning_rate=0.01),
    tf.keras.optimizers.Nadam(learning_rate=0.01),
    tf.keras.optimizers.Adamax(learning_rate=0.01)
]

optim_names = ["SGD","SGD+momentum","SGD+momentum+Nesterov",
               "Adagrad","RMSprop","Adam","AdamW","Nadam","Adamax"]

histories = {}

original_model = create_model()
initial_weights = original_model.get_weights()

for opt, name in zip(optimizers, optim_names):
    model = create_model()
    model.set_weights(initial_weights)
    model.compile(optimizer=opt, loss='mse')
    history = model.fit(x, y, epochs=15, verbose=0)
    histories[name] = history.history['loss']

plt.figure(figsize=(10,5))
for name in optim_names:
    plt.plot(range(1,16), histories[name], marker='o', label=name)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss vs Epoch for different optimizers on 3D->2D noisy data')
plt.legend()
plt.grid(True)
plt.show()
