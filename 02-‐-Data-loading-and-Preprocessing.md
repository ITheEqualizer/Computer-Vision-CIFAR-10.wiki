# 🧩 Page 2 — Data Loading & Preprocessing | بارگذاری و پیش‌پردازش داده

---

## 🔹 Code Block 4 — Load Dataset & Normalize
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
- CIFAR-10 dataset is loaded (60k images).  
- Images are resized 32×32 RGB.  
- Pixel values normalized to [0–1].  
- Labels reshaped from (N,1) to (N,).  
- Shapes printed for verification.

### توضیح (فارسی)
- دیتاست CIFAR-10 بارگذاری می‌شود.  
- تصاویر ۳۲×۳۲ با ۳ کانال رنگی هستند.  
- پیکسل‌ها به بازه [۰ تا ۱] نرمال‌سازی می‌شوند.  
- لیبل‌ها از (N,1) به (N,) تبدیل می‌شوند.  
- شکل داده‌ها برای اطمینان چاپ می‌شود.

---

## 🔹 Code Block 5 — Data Augmentation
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
Augmentation prevents overfitting by randomly modifying training images.  
These layers produce no trainable parameters.

### توضیح (فارسی)
Data Augmentation برای جلوگیری از overfitting استفاده می‌شود.  
این لایه‌ها پارامتری یاد نمی‌گیرند و فقط تصویر ورودی را تغییر می‌دهند.