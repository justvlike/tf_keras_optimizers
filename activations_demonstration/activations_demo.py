import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

def mish(x):
    return x * tf.math.tanh(tf.nn.softplus(x))

def hardtanh(x):
    return tf.clip_by_value(x, -1.0, 1.0)

def hardswish(x):
    return x * tf.nn.relu6(x + 3) / 6

def arctan(x):
    return tf.math.atan(x)

def sqnl(x):
    return tf.where(
        x > 2, 1.0,
        tf.where(
            x < -2, -1.0,
            x - (x * x * x) / 6
        )
    )

def bent_identity(x):
    return ((tf.sqrt(x * x + 1) - 1) / 2) + x

def gaussian(x):
    return tf.exp(-x * x)

def softshrink(x, lam=0.5):
    return tf.where(x > lam, x - lam,
        tf.where(x < -lam, x + lam, 0.0))

def tanhshrink(x):
    return x - tf.tanh(x)

def snake(x, alpha=1.0):
    return x + (1/alpha) * tf.sin(alpha * x) ** 2

activations = [
    # Identity / Linear
    ("identity", lambda x: x),

    # Keras activations
    ("relu", tf.keras.activations.relu),
    ("elu", tf.keras.activations.elu),
    ("selu", tf.keras.activations.selu),
    ("gelu", tf.keras.activations.gelu),
    ("softplus", tf.keras.activations.softplus),
    ("softsign", tf.keras.activations.softsign),
    ("sigmoid", tf.keras.activations.sigmoid),
    ("tanh", tf.keras.activations.tanh),
    ("hard_sigmoid", tf.keras.activations.hard_sigmoid),
    ("exponential", tf.keras.activations.exponential),
    ("silu_swish", tf.keras.activations.silu),  # swish = silu

    # tf.nn functions
    ("leaky_relu", tf.nn.leaky_relu),
    ("relu6", tf.nn.relu6),
    ("crelu", tf.nn.crelu),
    ("softmax_scalar", lambda x: tf.nn.softmax(tf.stack([x, x * 0]))[0]),
    ("log_softmax_scalar_demo", lambda x: tf.nn.log_softmax(tf.stack([x, x * 0]))[0]),

    # Addons-like / modern research
    ("mish", mish),
    ("hard_swish", hardswish),
    ("hard_tanh", hardtanh),

    # Rare / research
    ("arctan", arctan),
    ("sqnl", sqnl),
    ("bent_identity", bent_identity),
    ("gaussian", gaussian),
    ("softshrink", tanhshrink),
    ("tanhshrink", tanhshrink),
    ("snake", snake),
]

i = 15
name, func = activations[i]

x = np.linspace(-5, 5, 800).astype(np.float32)
x_tf = tf.constant(x)

y = func(x_tf)
y = tf.convert_to_tensor(y).numpy()

plt.figure(figsize=(7, 5))
plt.plot(x, y)
plt.title(name.upper())
plt.grid(True)
plt.axhline(0, color='black', linewidth=0.5)
plt.axvline(0, color='black', linewidth=0.5)
plt.show()

print("Activation Functions:")
for idx, (n, _) in enumerate(activations):
    print(f"{idx:2d}: {n}")
