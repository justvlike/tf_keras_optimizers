import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-2, 2, 200).reshape(-1,1)
y = 0.4*np.sin(x) + 0.6*np.cos(x)

def create_model():
    return tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation='gelu', input_shape=(1,)),
        tf.keras.layers.Dense(64, activation='gelu', input_shape=(1,)),
        tf.keras.layers.Dense(1)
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

optim_names = ["SGD","SGD+momentum","SGD+nesterov",
               "Adagrad","RMSprop","Adam","AdamW","Nadam","Adamax"]

histories = {}; original_model = create_model(); initial_weights = original_model.get_weights()

for opt, name in zip(optimizers, optim_names):
    model = create_model()
    model.set_weights(initial_weights)
    model.compile(optimizer=opt, loss='mse')
    history = model.fit(x, y, epochs=15, verbose=0)
    histories[name] = history.history['loss']

plt.figure(figsize=(10,5))
sgd_group = ["SGD","SGD+momentum","SGD+nesterov","Adagrad","RMSprop"]
adam_group = ["Adam","AdamW","Nadam","Adamax"]

for name in sgd_group:
    plt.plot(range(1,16), histories[name], label=name, linestyle='-')
for name in adam_group:
    plt.plot(range(1,16), histories[name], label=name, linestyle='--')

plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Loss vs Epoch for different optimizers')
plt.legend(); plt.grid(True); plt.show()