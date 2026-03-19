import numpy as np
import tensorflow as tf

x = np.linspace(-2, 2, 5).astype(np.float32)
y = tf.keras.activations.gelu(x)
print("Input: ", x)
print("Output: ", y)