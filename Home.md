# 🧠 Computer Vision Project Wiki | ویکی پروژه بینایی ماشین

This document explains each part of the training notebook step-by-step in **English and Persian**, with clear explanations separated per code block.

---

# 🧩 Code Block 1
```python
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
```

### Explanation (English)
This block imports all required libraries:
- `os` for file handling  
- `numpy` for numerical operations  
- `matplotlib` for plotting  
- `sklearn.metrics` for evaluation metrics  
- `tensorflow/keras` for building deep learning models  

### توضیح (فارسی)
این بخش تمام کتابخانه‌های مورد نیاز را وارد می‌کند:
- `os` برای مدیریت فایل‌ها  
- `numpy` برای عملیات عددی  
- `matplotlib` برای رسم نمودار  
- `sklearn.metrics` برای ارزیابی مدل  
- `tensorflow/keras` برای ساخت مدل یادگیری عمیق  

---

# 🧩 Code Block 2
```python
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

print(tf.__version__)
```

### Explanation (English)
We set a seed to make results repeatable.  
Randomness in Numpy and TensorFlow becomes fixed, ensuring consistent output each run.

### توضیح (فارسی)
برای تکرارپذیر شدن نتایج یک Seed تعیین می‌کنیم.  
این کار باعث می‌شود عملیات تصادفی Numpy و TensorFlow نتایج یکسانی تولید کنند.

---

# 🧩 Code Block 3
```python
BATCH_SIZE = 64
EPOCHS = 30
LR = 1e-3

MODEL_DIR = "saved_model"
BEST_WEIGHTS_PATH = os.path.join(MODEL_DIR, 'best_weights.weights.h5')
os.makedirs(MODEL_DIR, exist_ok=True)
```

### Explanation (English)
- Batch size 64 is a good balance for training speed and memory usage.  
- Training runs for 30 epochs unless callbacks stop earlier.  
- Learning rate `1e-3` is a common starting point for Adam.  
- A folder is created to save best model weights.

### توضیح (فارسی)
- مقدار ۶۴ برای Batch تعادل خوبی بین سرعت و مصرف حافظه دارد.  
- آموزش تا ۳۰ دوره ادامه دارد مگر EarlyStopping فعال شود.  
- نرخ یادگیری `1e-3` مقدار استاندارد برای Adam است.  
- پوشه‌ای برای ذخیره بهترین وزن‌های مدل ساخته می‌شود.

---

# 🧩 Code Block 4
```python
(x_train , y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

num_classes = 10
input_shape = (32, 32, 3)

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

y_train = y_train.reshape(-1)
y_test = y_test.reshape(-1)

print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)
```

### Explanation (English)
- Loads CIFAR-10 dataset.  
- Defines number of classes (10).  
- Input shape is 32×32 RGB.  
- Images normalized to [0,1].  
- Labels reshaped from `(N,1)` to `(N,)`.

### توضیح (فارسی)
- دیتاست CIFAR-10 بارگذاری می‌شود.  
- تعداد کلاس‌ها ۱۰ تعیین می‌شود.  
- ورودی تصاویر ۳۲×۳۲ رنگی است.  
- تصاویر نرمال‌سازی می‌شوند.  
- لیبل‌ها از `(N,1)` به `(N,)` تبدیل می‌شوند.

---

# 🧩 Code Block 5
```python
data_augmentation = keras.Sequential(
    [
    layers.RandomFlip("horiozontal", seed=SEED),
    layers.RandomRotation(0.08, seed=SEED),
    layers.RandomZoom(0.1, seed=SEED),
    ],
    name = 'augment'
)
data_augmentation.summary()
```

### Explanation (English)
Data augmentation prevents overfitting by randomly altering images during training.  
These layers do not learn parameters.

### توضیح (فارسی)
Data Augmentation برای جلوگیری از overfitting استفاده می‌شود و تصاویر را هنگام آموزش تغییر می‌دهد.  
این لایه‌ها پارامتری یاد نمی‌گیرند.

---

# 🧩 Code Block 6 — CNN Model
```python
def build_model():
    inputs = keras.Input(shape=input_shape)
    x = data_augmentation(inputs)
    ...
    return model
```

### Explanation (English)
Model consists of 3 convolutional blocks with increasing filter counts (32 → 64 → 128).  
Each block includes:
- Convolution layers (feature extraction)  
- BatchNormalization  
- ReLU activation  
- MaxPooling (reduces spatial size)  
- Dropout (prevents overfitting)  

Final layers:
- Flatten → converts feature maps to vector  
- Dense(256) → learns high-level representations  
- Dense(10, softmax) → outputs class probabilities  

### توضیح (فارسی)
مدل شامل ۳ بلوک کانولوشنی با تعداد فیلتر افزایشی (۳۲ → ۶۴ → ۱۲۸) است.  
هر بلوک شامل:
- لایه کانولوشن (استخراج ویژگی‌ها)  
- BatchNormalization  
- تابع فعال‌سازی ReLU  
- MaxPooling (کاهش اندازه تصویر)  
- Dropout (جلوگیری از overfitting)  

لایه‌های پایانی:
- Flatten → تبدیل ویژگی‌ها به بردار  
- Dense(256) → یادگیری ویژگی‌های سطح بالا  
- Dense(10, softmax) → خروجی احتمال برای ۱۰ کلاس  

---

# 🧩 Code Block 7
```python
model.compile(
    optimizer = keras.optimizers.Adam(LR),
    loss = keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)
```

### Explanation (English)
- Adam optimizer updates model weights.  
- Loss function chosen because labels are integers (not one-hot).  
- Accuracy metric shows performance during training.

### توضیح (فارسی)
- Adam وزن‌های مدل را آپدیت می‌کند.  
- چون لیبل‌ها عددی هستند، از SparseCategoricalCrossentropy استفاده می‌شود.  
- معیار accuracy نحوه عملکرد مدل را نشان می‌دهد.

---

# 🧩 Code Block 8 — Dataset Preparation
```python
val_ratio = 0.1
...
```

### Explanation (English)
- 10% of training data is used for validation.  
- `tf.data.Dataset` is used for efficiency.  
- Shuffle randomizes order of samples.  
- Batching improves performance.  
- Prefetching prepares next batch while training current one.

### توضیح (فارسی)
- ده درصد داده آموزش برای اعتبارسنجی جدا می‌شود.  
- داده‌ها به `tf.data.Dataset` تبدیل می‌شوند.  
- Shuffle ترتیب داده‌ها را تصادفی می‌کند.  
- Batch سرعت آموزش را افزایش می‌دهد.  
- Prefetch از بیکار شدن GPU جلوگیری می‌کند.

---

# 🧩 Code Block 9 — Callbacks
```python
callbacks = [
    EarlyStopping(...),
    ReduceLROnPlateau(...),
    ModelCheckpoint(...)
]
```

### Explanation (English)
- EarlyStopping stops training if model stops improving.  
- ReduceLROnPlateau decreases learning rate upon stagnation.  
- ModelCheckpoint saves the best model weights.

### توضیح (فارسی)
- EarlyStopping آموزش را در صورت عدم پیشرفت متوقف می‌کند.  
- ReduceLROnPlateau نرخ یادگیری را کاهش می‌دهد.  
- ModelCheckpoint بهترین وزن‌های مدل را ذخیره می‌کند.

---

# 🧩 Code Block 10 — Training
```python
history = model.fit(...)
```

### Explanation (English)
The model is trained using training and validation datasets.  
Callbacks are checked after each epoch.  

### توضیح (فارسی)
مدل با داده‌های آموزش و اعتبارسنجی تمرین داده می‌شود.  
Callbacks پس از هر epoch بررسی می‌شوند.

---

# 🧩 Code Block 11 — Load Best Weights
```python
if os.path.exists(BEST_WEIGHTS_PATH):
    model.load_weights(BEST_WEIGHTS_PATH)
```

### Explanation (English)
Ensures the best-performing weights are loaded after training.

### توضیح (فارسی)
این بخش بهترین وزن‌های ذخیره‌شده را بارگذاری می‌کند.

---

# 🧩 Code Block 12 — Evaluation
```python
test_loss, test_acc = model.evaluate(test_ds)
```

### Explanation (English)
- Evaluate returns model accuracy and loss on test data.  
- Predictions are generated and converted to class IDs.  
- Classification report and confusion matrix show detailed performance.

### توضیح (فارسی)
- تابع evaluate دقت و خطا را بر روی داده تست محاسبه می‌کند.  
- پیش‌بینی‌ها تولید شده و به شماره کلاس تبدیل می‌شود.  
- گزارش طبقه‌بندی و ماتریس سردرگمی عملکرد مدل را نشان می‌دهند.

---

# 🧩 Code Block 13 — Plot Training Curves
```python
plot_history(history)
```

### Explanation (English)
Plots show:
- Training vs validation accuracy  
- Training vs validation loss  
Used to detect overfitting/underfitting.

### توضیح (فارسی)
نمودارها نمایش می‌دهند:
- دقت آموزش و اعتبارسنجی  
- خطای آموزش و اعتبارسنجی  
برای تشخیص overfitting یا underfitting استفاده می‌شود.

---

# 🧩 Code Block 14 — Show Predictions
```python
show_predictions(x_test, y_test, y_pred)
```

### Explanation (English)
Displays random test images with:
- True label  
- Predicted label  

### توضیح (فارسی)
چند تصویر تست به همراه:
- کلاس واقعی  
- کلاس پیش‌بینی‌شده  
نمایش داده می‌شود.

---

# 🧩 Code Block 15 — Save Full Model
```python
model.save(FULL_MODEL_PATH)
```

### Explanation (English)
Saves:
- Model architecture  
- Weights  
- Optimizer state  
- Compile settings  

### توضیح (فارسی)
این خط کل مدل را ذخیره می‌کند شامل:
- معماری شبکه  
- وزن‌ها  
- وضعیت optimizer  
- تنظیمات کامپایل  

---

# 🧩 Code Block 16 — Predict Custom Image
```python
def predict_image(img_path):
    ...
```

### Explanation (English)
- Loads an external image  
- Resizes to model input  
- Normalizes pixel values  
- Predicts class and confidence  

### توضیح (فارسی)
- تصویر خارجی بارگذاری می‌شود  
- به اندازه ورودی مدل تغییر اندازه می‌دهد  
- نرمال‌سازی می‌شود  
- کلاس و درصد اطمینان پیش‌بینی می‌شود  

---