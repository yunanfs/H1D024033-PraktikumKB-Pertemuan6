import numpy as np
import matplotlib.pyplot as plt

class Perceptron:
    # Konstruktor untuk menyimpan learning rate dan max epoch
    def __init__(self, alpha=0.1, epoch=10):
        self.alpha = alpha
        self.epoch = epoch

    # Fungsi menghitung nilai y_in atau net
    def weighted_sum(self, X):
        return np.dot(X, self.w_[1:]) + self.w_[0]

    # Fungsi menerapkan fungsi aktivasi bipolar
    def predict(self, X):
        return np.where(self.weighted_sum(X) >= 0.0, 1, -1)

    # Fungsi membuat simulasi garis pemisah data
    def plot_decision_boundary(self, X, t, epoch):
        plt.figure()
        # Membuat titik data input
        plt.scatter(X[:, 0], X[:, 1], c=t.ravel(), marker='o',
                    edgecolors='k', cmap=plt.cm.RdYlBu)
        
        # Menentukan limit tampilan bidang grafik
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        
        # Membuat garis pemisah
        x_vals = np.linspace(x_min, x_max, 100)
        # Rumus garis: w1*x1 + w2*x2 + b = 0 => x2 = -(b + w1*x1) / w2
        if self.w_[2] != 0:
            y_vals = -(self.w_[0] + self.w_[1] * x_vals) / self.w_[2]
            plt.plot(x_vals, y_vals, 'b', label=f'Decision boundary (Epoch {epoch+1})')
        
        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)
        plt.title(f"Decision Boundary Pada Epoch {epoch+1}")
        plt.xlabel('X1')
        plt.ylabel('X2')
        plt.legend()
        plt.show()

    # Fungsi utama pelatihan Perceptron
    def fit(self, X, t):
        # Inisialisasi bobot (w1, w2) dan bias (w0) awal = 0
        self.w_ = np.zeros(1 + X.shape[1])
        
        # Menyimpan hasil pada file teks
        with open("HasilPerceptron.txt", "w") as f:
            f.write("Masalah OR dengan Perceptron\n")
            f.write("----------------------------\n")
            f.write(f"Input :\n{X}\n")
            f.write(f"Target:\n{t}\n")
            f.write(f"Bobot awal : {self.w_[1:]}\n")
            f.write(f"Bias awal  : {self.w_[0]}\n")
            f.write(f"Learning rate: {self.alpha}\n")
            f.write(f"Max Epoch    : {self.epoch}\n")

            # Iterasi Perceptron (Epoch)
            for ep in range(self.epoch):
                f.write(f"\nEpoch {ep + 1}/{self.epoch}\n")
                f.write("-----\n")
                errors_list = []
                
                # Iterasi setiap data input
                for xi, target in zip(X, t):
                    y_pred = self.predict(xi)
                    error = target[0] - y_pred
                    errors_list.append(error)
                    
                    # Update bobot dan bias dengan Delta Rule
                    update = self.alpha * error
                    self.w_[1:] += update * xi
                    self.w_[0] += update
                    
                    f.write(f"Input: {xi}, Target: {target[0]}, Predict: {y_pred}, "
                            f"Error: {error}, Bobot: {self.w_[1:]}, Bias: {self.w_[0]}\n")
                
                # Visualisasi tiap akhir epoch
                self.plot_decision_boundary(X, t, ep)
                
                sse = sum(np.array(errors_list)**2)
                f.write(f"Sum Square Error (SSE): {sse}\n")
                
                # Cek kondisi berhenti (SSE = 0)
                if sse == 0:
                    f.write("\nPelatihan berhenti karena SSE mencapai target (0).\n")
                    break
                elif ep + 1 == self.epoch:
                    f.write("\nPelatihan berhenti karena max epoch tercapai.\n")

            f.write(f"\nBobot akhir: {self.w_[1:]}\n")
            f.write(f"Bias akhir : {self.w_[0]}")