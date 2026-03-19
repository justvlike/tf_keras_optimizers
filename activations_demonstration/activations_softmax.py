import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# базовый вектор
base = np.array([1.0, 0.5, 0.1], dtype=np.float32)

# будем менять только первый элемент
x_vals = np.linspace(-2, 4, 200)

y1, y2, y3 = [], [], []

for x in x_vals:
    vec = tf.constant([x, base[1], base[2]])
    probs = tf.nn.softmax(vec).numpy()

    y1.append(probs[0])
    y2.append(probs[1])
    y3.append(probs[2])

plt.figure(figsize=(7, 5))
plt.plot(x_vals, y1, label='input 1 = x')
plt.plot(x_vals, y2, label='input 2 = 0.5')
plt.plot(x_vals, y3, label='input 3 = 0.1')

plt.title("Softmax: Probability Distribution Change")
plt.xlabel("Input value (x)")
plt.ylabel("Probability")
plt.legend()
plt.grid(True)
plt.show()