import numpy as np
from Perceptron import Perceptron 

X = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
t = np.array([[1], [1], [1], [-1]])

# Eksperimen dengan 20 epoch dan learning rate rendah
model = Perceptron(alpha=0.0001, epoch=20)
model.fit(X, t)

print("Proses selesai. Perhatikan pergerakan garis pada setiap jendela grafik.")