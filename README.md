# Pertemuan 6 — Perceptron & Backpropagation

**Mata Kuliah:** Praktikum Kecerdasan Buatan  
**Nama:** Yunan Faila Sofi
**NIM:** H1D024033  
**Materi:** Jaringan Saraf Tiruan — Perceptron & Backpropagation

---

## 📚 Daftar Isi

1. [Deskripsi Materi](#deskripsi-materi)
2. [Perceptron](#perceptron)
   - [Konsep Dasar](#konsep-dasar-perceptron)
   - [Algoritma](#algoritma-perceptron)
   - [Fungsi Aktivasi](#fungsi-aktivasi-perceptron)
   - [Implementasi](#implementasi-perceptron)
   - [Hasil Eksperimen](#hasil-eksperimen-perceptron)
3. [Backpropagation](#backpropagation)
   - [Konsep Dasar](#konsep-dasar-backpropagation)
   - [Arsitektur Jaringan](#arsitektur-jaringan)
   - [Algoritma](#algoritma-backpropagation)
   - [Fungsi Aktivasi](#fungsi-aktivasi-backpropagation)
   - [Implementasi](#implementasi-backpropagation)
   - [Hasil Eksperimen](#hasil-eksperimen-backpropagation)
4. [Struktur File](#struktur-file)
5. [Cara Menjalankan](#cara-menjalankan)
6. [Kesimpulan](#kesimpulan)

---

## Deskripsi Materi

Pada pertemuan ini dipelajari dua algoritma fundamental dalam **Jaringan Saraf Tiruan (Artificial Neural Network)**:

| Algoritma | Tipe Jaringan | Kasus Uji |
|---|---|---|
| **Perceptron** | Single-layer (1 lapisan) | Masalah OR (bipolar) |
| **Backpropagation** | Multi-layer (2 lapisan tersembunyi) | Masalah XOR (bipolar) |

Keduanya menggunakan representasi **bipolar** `{-1, +1}` sebagai pengganti biner `{0, 1}`.

---

## Perceptron

### Konsep Dasar Perceptron

**Perceptron** adalah model jaringan saraf tiruan paling sederhana yang terdiri dari **satu lapisan** neuron. Perceptron hanya mampu menyelesaikan masalah yang **linearly separable** (dapat dipisahkan secara linier), seperti fungsi logika OR dan AND.

**Prinsip kerja:**
- Setiap input dikalikan dengan bobot masing-masing.
- Semua hasil perkalian dijumlahkan bersama dengan bias.
- Hasil penjumlahan dilewatkan ke **fungsi aktivasi**.
- Jika prediksi tidak sesuai target, bobot diperbarui menggunakan **Delta Rule**.

### Algoritma Perceptron

```
1. Inisialisasi bobot (w) dan bias (b) = 0
2. Tentukan learning rate (α) dan max epoch
3. Ulangi untuk setiap epoch:
   a. Untuk setiap pasang data (xi, target):
      i.  Hitung y_in = b + Σ(xi * wi)
      ii. Terapkan fungsi aktivasi → y_pred
      iii.Hitung error = target - y_pred
      iv. Perbarui bobot: wi = wi + α * error * xi
      v.  Perbarui bias : b  = b  + α * error
   b. Hitung Sum Square Error (SSE)
4. Berhenti jika SSE = 0 atau epoch maksimum tercapai
```

### Fungsi Aktivasi Perceptron

Fungsi aktivasi yang digunakan adalah **fungsi step bipolar**:

$$
f(y_{in}) =
\begin{cases}
+1 & \text{jika } y_{in} \geq 0 \\
-1 & \text{jika } y_{in} < 0
\end{cases}
$$

### Implementasi Perceptron

Terdapat dua file utama:

**`Perceptron.py`** — Kelas utama Perceptron
```python
class Perceptron:
    def __init__(self, alpha=0.1, epoch=10):
        self.alpha = alpha   # Learning rate
        self.epoch = epoch   # Maksimum epoch

    def weighted_sum(self, X):
        # Menghitung y_in = w0 + X·w[1:]
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def predict(self, X):
        # Fungsi aktivasi step bipolar
        return np.where(self.weighted_sum(X) >= 0.0, 1, -1)

    def fit(self, X, t):
        # Inisialisasi bobot dan bias = 0
        self.w_ = np.zeros(1 + X.shape[1])
        # ... proses pelatihan ...
```

**`PerceptronOR.py`** — Driver program masalah OR
```python
X = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])  # Input bipolar
t = np.array([[1], [1], [1], [-1]])                  # Target OR bipolar

model = Perceptron(alpha=0.0001, epoch=20)
model.fit(X, t)
```

**Tabel kebenaran OR (representasi bipolar):**

| X1 | X2 | Target |
|:--:|:--:|:------:|
| +1 | +1 |   +1   |
| +1 | -1 |   +1   |
| -1 | +1 |   +1   |
| -1 | -1 |   -1   |

**Parameter Eksperimen:**
- Learning rate (α): `0.0001` *(sangat kecil untuk melihat pergerakan bobot)*
- Max epoch: `20`
- Bobot awal: `[0, 0]`
- Bias awal: `0`

### Hasil Eksperimen Perceptron

Pelatihan berhenti pada **Epoch ke-3** karena SSE = 0.

| Epoch | SSE | Keterangan |
|:-----:|:---:|:-----------|
| 1 | 4 | Masih ada error |
| 2 | 8 | Error meningkat sementara |
| 3 | 0 | ✅ Pelatihan berhenti — SSE = 0 |

**Bobot akhir:**
```
w1 = 2e-6,  w2 = 2e-6,  bias = 2e-6
```

Hasil pelatihan tersimpan di [`HasilPerceptron.txt`](HasilPerceptron.txt).

---

## Backpropagation

### Konsep Dasar Backpropagation

**Backpropagation** adalah algoritma pelatihan untuk **jaringan saraf multi-lapisan (Multi-Layer Perceptron / MLP)**. Berbeda dengan Perceptron, Backpropagation mampu menyelesaikan masalah yang **tidak linearly separable**, seperti fungsi logika **XOR**.

Proses terdiri dari dua fase utama:
1. **Forward Propagation** — Hitung output dari input menuju output layer
2. **Backward Propagation** — Hitung error dan sebarkan ke belakang untuk memperbarui bobot

### Arsitektur Jaringan

```
Input Layer      Hidden Layer     Output Layer
  (2 neuron)      (2 neuron)       (1 neuron)

    x1  ─────┐                ┌─── y
             ├──► h1 ─────────┤
    x2  ─────┤                │
             └──► h2 ─────────┘
```

| Komponen | Jumlah Neuron |
|---|:---:|
| Input layer | 2 |
| Hidden layer | 2 |
| Output layer | 1 |

Bobot dan bias diinisialisasi secara **random** menggunakan `np.random.rand()`.

### Algoritma Backpropagation

#### Fase 1: Forward Propagation
```
Untuk setiap data input xi:
  1. Hitung input ke hidden layer:
     h_in = xi · W_hidden + b_hidden

  2. Aktivasi hidden layer:
     h = tanh(h_in)

  3. Hitung input ke output layer:
     y_in = h · W_output + b_output

  4. Aktivasi output layer:
     y = tanh(y_in)
```

#### Fase 2: Backward Propagation
```
  5. Hitung error output:
     error = target - y

  6. Hitung delta output:
     d_y = error * (1 - y²)    ← turunan tanh

  7. Propagasikan error ke hidden layer:
     error_h = d_y · W_output^T

  8. Hitung delta hidden:
     d_h = error_h * (1 - h²)   ← turunan tanh

  9. Perbarui bobot dan bias output layer:
     W_output += α * h^T · d_y
     b_output += α * Σ(d_y)

  10. Perbarui bobot dan bias hidden layer:
      W_hidden += α * xi^T · d_h
      b_hidden += α * Σ(d_h)

  11. Hitung SSE dan cek kondisi berhenti
```

### Fungsi Aktivasi Backpropagation

Fungsi aktivasi yang digunakan adalah **Sigmoid Bipolar** (tanh):

$$
f(x) = \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

**Turunan tanh** (digunakan pada fase backward):

$$
f'(x) = 1 - f(x)^2
$$

> Keunggulan tanh: output berkisar antara `[-1, +1]`, cocok untuk representasi bipolar.

### Implementasi Backpropagation

**`Backpropagation.py`** — Kelas utama Backpropagation
```python
class Backpropagation:
    def __init__(self, alpha, epoch, target_error):
        self.alpha = alpha               # Learning rate
        self.epoch = epoch               # Maksimum epoch
        self.target_error = target_error # Threshold SSE untuk berhenti

        # Inisialisasi bobot dan bias secara random
        self.w_hidden = np.random.rand(2, 2)   # Bobot hidden layer (2x2)
        self.b_hidden = np.random.rand(1, 2)   # Bias hidden layer
        self.w_output = np.random.rand(2, 1)   # Bobot output layer (2x1)
        self.b_output = np.random.rand(1, 1)   # Bias output layer

    def bi_sigmoid(self, x):
        return np.tanh(x)        # Fungsi aktivasi tanh

    def deriv_bi_sigmoid(self, x):
        return 1 - x**2          # Turunan tanh
```

**`Backpropagation_xor.py`** — Driver program masalah XOR
```python
X = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])  # Input bipolar
t = np.array([[-1], [1], [1], [-1]])                 # Target XOR bipolar

model = Backpropagation(alpha=0.3, epoch=1000, target_error=0.001)
model.fit(X, t)
```

**Tabel kebenaran XOR (representasi bipolar):**

| X1 | X2 | Target |
|:--:|:--:|:------:|
| +1 | +1 |   -1   |
| +1 | -1 |   +1   |
| -1 | +1 |   +1   |
| -1 | -1 |   -1   |

**Parameter Eksperimen:**
- Learning rate (α): `0.3`
- Max epoch: `1000`
- Target error (SSE): `0.001`
- Bobot awal: random

### Hasil Eksperimen Backpropagation

Jaringan dilatih hingga **SSE < 0.001** atau mencapai epoch maksimum 1000.

Hasil pelatihan lengkap tersimpan di [`hasilBackpropagation.txt`](hasilBackpropagation.txt), mencakup:
- Nilai bobot dan bias setiap iterasi data per epoch
- Nilai delta output dan delta hidden layer
- SSE setiap epoch
- Bobot akhir semua layer

---

## Struktur File

```
pertemuan6/
├── Perceptron.py            # Kelas Perceptron (single-layer)
├── PerceptronOR.py          # Driver program — masalah OR bipolar
├── Backpropagation.py       # Kelas Backpropagation (multi-layer)
├── Backpropagation_xor.py   # Driver program — masalah XOR bipolar
├── HasilPerceptron.txt      # Output log pelatihan Perceptron
├── hasilBackpropagation.txt # Output log pelatihan Backpropagation
├── Pert6.pdf                # Modul/materi pertemuan 6
└── README.md                # Dokumentasi ini
```

---

## Cara Menjalankan

### Prasyarat
Pastikan Python dan library berikut sudah terpasang:
```bash
pip install numpy matplotlib
```

### Menjalankan Perceptron (Masalah OR)
```bash
cd pertemuan6
python PerceptronOR.py
```
Program akan:
- Mencetak status pelatihan ke terminal
- Menampilkan **visualisasi decision boundary** setiap epoch
- Menyimpan log pelatihan ke `HasilPerceptron.txt`

### Menjalankan Backpropagation (Masalah XOR)
```bash
cd pertemuan6
python Backpropagation_xor.py
```
Program akan:
- Melatih jaringan hingga SSE < 0.001 atau epoch maksimum
- Menampilkan **grafik konvergensi error** setiap epoch
- Menyimpan log lengkap ke `hasilBackpropagation.txt`

---

## Kesimpulan

| Aspek | Perceptron | Backpropagation |
|---|---|---|
| **Jenis masalah** | Linearly separable (OR, AND) | Non-linearly separable (XOR) |
| **Jumlah lapisan** | 1 lapisan (single-layer) | 3 lapisan (input–hidden–output) |
| **Fungsi aktivasi** | Step function bipolar | Sigmoid bipolar (tanh) |
| **Update bobot** | Delta Rule (langsung) | Gradient descent (mundur) |
| **Kecepatan konvergensi** | Cepat (masalah sederhana) | Lambat (butuh banyak epoch) |
| **Kemampuan** | Terbatas | Lebih umum dan fleksibel |

> **Kesimpulan utama:** Perceptron tidak mampu menyelesaikan XOR karena tidak linearly separable. Backpropagation dengan hidden layer mampu memetakan hubungan non-linear tersebut melalui proses propagasi error secara mundur.

---

*Praktikum Kecerdasan Buatan — Semester 4*
