# 🧩 Page 1 — Setup & Imports | راه‌اندازی و ایمپورت‌ها

This section includes the imports, random seed setup, and hyperparameter definitions.

---

## 🔹 Code Block 1 — Imports
```python
import os
import numpy np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
```

### Explanation (English)
We import all required libraries:
- `os` for file operations  
- `numpy` for numerical computations  
- `matplotlib` for visualization  
- `sklearn.metrics` for performance evaluation  
- `tensorflow/keras` for building and training deep learning models  

### توضیح (فارسی)
تمام کتابخانه‌های لازم برای اجرای پروژه وارد می‌شوند:
- `os` برای مدیریت فایل  
- `numpy` برای محاسبات عددی  
- `matplotlib` برای رسم نمودار  
- `sklearn.metrics` برای ارزیابی مدل  
- `tensorflow/keras` برای ساخت و آموزش مدل  

---

## 🔹 Code Block 2 — Seed Setup
```python
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

print(tf.__version__)
```

### Explanation (English)
We set a seed to avoid randomness and ensure repeatable training results.  
Both NumPy and TensorFlow randomness are fixed to the same seed.  
We print TensorFlow version to confirm successful installation.

### توضیح (فارسی)
برای تکرارپذیر شدن نتایج، Seed تنظیم می‌کنیم.  
به این ترتیب تصادفی بودن NumPy و TensorFlow کنترل می‌شود.  
نسخه TensorFlow برای اطمینان از نصب صحیح چاپ می‌شود.

---

## 🔹 Code Block 3 — Hyperparameters & Model Folder
```python
BATCH_SIZE = 64
EPOCHS = 30
LR = 1e-3

MODEL_DIR = "saved_model"
BEST_WEIGHTS_PATH = os.path.join(MODEL_DIR, 'best_weights.weights.h5')
os.makedirs(MODEL_DIR, exist_ok=True)
```

### Explanation (English)
- A batch size of 64 balances speed vs memory usage.  
- Training is set to run for 30 epochs.  
- Learning rate of `1e-3` is a common start for Adam.  
- A directory is created to store best model weights.

### توضیح (فارسی)
- اندازه Batch برابر ۶۴ برای تعادل سرعت و حافظه مناسب است.  
- مدل برای ۳۰ ایپاک آموزش می‌بیند.  
- نرخ یادگیری `1e-3` مقدار استاندارد برای Adam است.  
- فولدری برای ذخیره بهترین وزن‌ها ایجاد می‌شود.