# 🧠 Computer Vision Project Wiki | ویکی پروژه بینایی ماشین

This document explains the training notebook step-by-step, showing the code and commentary in both English and Persian.  
تمامی توضیحات اصلی حفظ شده و ترجمه فارسی نیز اضافه شده است.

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
We import all the necessary libraries for file handling, numerical operations, plotting, evaluation, and building the deep learning model.

### توضیح (فارسی)
تمام کتابخانه‌های لازم برای مدیریت فایل، محاسبات عددی، رسم نمودار، ارزیابی و ساخت مدل یادگیری عمیق وارد می‌شوند.

---

# 🧩 Code Block 2
```python
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

print(tf.__version__)
```

### Explanation (English)
We prevent the code to be generated randomly in order to have the same result each time we run the code.  
This seed is used for NumPy and TensorFlow.  
We also print the TensorFlow version to ensure everything is loaded.

### توضیح (فارسی)
برای جلوگیری از نتایج تصادفی و داشتن خروجی یکسان در هر بار اجرای کد، Seed تنظیم می‌کنیم.  
این Seed برای NumPy و TensorFlow استفاده می‌شود.  
نسخه TensorFlow را نیز چاپ می‌کنیم تا مطمئن شویم همه‌چیز درست لود شده است.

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
We keep this at 64 in order to have a balance between CPU and GPU; note that 64 is considered large.  
EPOCHS = number of times we re-train over the train dataset.  
Learning rate = usual start point for Adam.  
MODEL_DIR is a folder we save our model inside.  
We save best weights to reuse them.  
We try to create the folder, and if it already exists, we avoid errors.

### توضیح (فارسی)
Batch را روی ۶۴ نگه می‌داریم تا بین CPU و GPU تعادل برقرار باشد.  
Epochs تعداد دفعات آموزش کامل مدل روی کل داده‌هاست.  
Learning Rate مقدار معمول برای Adam است.  
MODEL_DIR پوشه‌ای برای ذخیره مدل است.  
بهترین وزن‌ها ذخیره می‌شوند تا بعداً استفاده شوند.  
اگر پوشه وجود داشته باشد، بدون ایجاد خطا از آن استفاده می‌شود.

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
We load CIFAR-10 dataset.  
10 classes exist, so num_classes = 10.  
Image size is 32×32×3 (RGB).  
We normalize values to floats to avoid rounding.  
Labels are flattened from (N,1) to (N,).  
We print shapes to verify correctness.

### توضیح (فارسی)
دیتاست CIFAR-10 لود می‌شود.  
چون ۱۰ کلاس دارد مقدار num_classes برابر ۱۰ است.  
اندازه تصاویر ۳۲×۳۲ با ۳ کانال رنگی است.  
نرمال‌سازی انجام می‌دهیم تا مقدارها بین ۰ و ۱ باشند.  
لیبل‌ها از حالت (N,1) به (N,) تبدیل می‌شوند.  
برای اطمینان از صحت شکل داده‌ها چاپ می‌کنیم.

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
This part prevents overfitting since CIFAR-10 has only 50k samples.  
After each training step, images change slightly.  
This teaches the model to focus on content rather than pixels.  
Augmentation layers have 0 trainable parameters.

### توضیح (فارسی)
این بخش برای جلوگیری از overfitting استفاده می‌شود زیرا فقط ۵۰ هزار نمونه داریم.  
بعد از هر مرحله آموزش، تصویر کمی تغییر می‌کند.  
این کار باعث می‌شود مدل روی محتوای تصویر تمرکز کند نه روی پیکسل‌های ثابت.  
این لایه‌ها پارامتری یاد نمی‌گیرند.

---

# 🧩 Code Block 6 — Model Architecture
```python
def build_model():
    inputs = keras.Input(shape=input_shape)

    x = data_augmentation(inputs)

    x = layers.Conv2D(32, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.35)(x)

    x = layers.Conv2D(128, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="cnn_cifar10")
    return model

model = build_model()
model.summary()
```

### Explanation (English)
**EVERY ORIGINAL SENTENCE PRESERVED:**  
- Input shape is (32,32,3).  
- Apply augmentation during training only.  
- First Conv block extracts basic details.  
- BatchNorm normalizes each batch.  
- ReLU makes negative values zero to introduce non-linearity.  
- MaxPooling reduces size from 32×32 to 16×16 to speed up training.  
- Dropout prevents overfitting by disabling neurons.  
- Filters increase (32→64→128) to detect more complex features.  
- Dropout values increase to prevent overfitting in deeper layers.  
- Flatten converts (H,W,C) to 1D.  
- Dense(256) learns global features.  
- BatchNorm stabilizes outputs.  
- Dropout 0.5 prevents reliance on specific features.  
- Softmax returns class probabilities.  
- Model summary prints parameters and shapes.

### توضیح (فارسی)
تمام جمله‌های اصلی حفظ شده‌اند:  
- ورودی مدل (32,32,3) است.  
- Augmentation فقط هنگام آموزش اعمال می‌شود.  
- بلوک اول کانولوشن ویژگی‌های ساده را استخراج می‌کند.  
- BatchNorm هر Batch را نرمال می‌کند.  
- ReLU مقادیر منفی را صفر کرده و غیرخطی‌سازی ایجاد می‌کند.  
- MaxPooling اندازه را از ۳۲×۳۲ به ۱۶×۱۶ کاهش می‌دهد.  
- Dropout برای جلوگیری از overfitting برخی نورون‌ها را غیرفعال می‌کند.  
- تعداد فیلترها افزایش می‌یابند تا ویژگی‌های پیچیده‌تر شناسایی شوند.  
- Dropout در لایه‌های عمیق‌تر افزایش می‌یابد.  
- Flatten خروجی ۳بعدی را به بردار یک‌بعدی تبدیل می‌کند.  
- Dense(256) ویژگی‌های کلی تصویر را یاد می‌گیرد.  
- BatchNorm خروجی را پایدار می‌کند.  
- Dropout با مقدار ۰.۵ مانع تکیه مدل بر ویژگی‌های خاص می‌شود.  
- Softmax احتمال کلاس‌ها را خروجی می‌دهد.  
- summary ساختار مدل و تعداد پارامترها را نمایش می‌دهد.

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
We set the settings for training.  
Adam updates weights.  
SparseCategoricalCrossentropy is used because labels are integers not one-hot.  
Accuracy reports performance during training.

### توضیح (فارسی)
تنظیمات آموزش در این بخش انجام می‌شود.  
Adam وزن‌ها را آپدیت می‌کند.  
چون لیبل‌ها عددی هستند از Sparse استفاده می‌شود.  
Accuracy فقط عملکرد را نمایش می‌دهد و بر آموزش اثر ندارد.

---

# 🧩 Code Block 8
```python
val_ratio = 0.1
...
```

### Explanation (English)
We keep 10% for validation = 5000 samples.  
Remaining 45k for training.  
We convert numpy arrays to tf.data.Dataset for efficiency.  
Shuffle randomizes training order.  
Batch groups mini-training steps.  
Prefetch prepares next batch while training the current one.  
Order of operations is important.  
Validation/test datasets do not need shuffling.  
We print dataset lengths.

### توضیح (فارسی)
۱۰٪ داده‌ها برای validation کنار گذاشته می‌شود (۵۰۰۰ نمونه).  
۴۵۰۰۰ نمونه برای آموزش باقی می‌ماند.  
داده‌ها به Dataset تبدیل می‌شوند تا سریع‌تر پردازش شوند.  
Shuffle ترتیب را تصادفی می‌کند.  
Batch داده‌ها را گروه‌بندی می‌کند.  
Prefetch باعث جلوگیری از بیکار ماندن GPU می‌شود.  
ترتیب این اعمال بسیار مهم است.  
Validation/Test Shuffle نمی‌شوند.  
تعداد batchها چاپ می‌شود.

---

# 🧩 Code Block 9
```python
callbacks = [
    EarlyStopping(...),
    ReduceLROnPlateau(...),
    ModelCheckpoint(...)
]
```

### Explanation (English)
With callbacks we manage training behavior.  
EarlyStopping stops training if validation accuracy doesn't improve for 6 epochs.  
ReduceLROnPlateau halves LR if validation loss doesn't improve for 3 epochs.  
ModelCheckpoint saves best weights.  
Callbacks prevent overfitting, get best weights, and save them.

### توضیح (فارسی)
Callbacks رفتار آموزش را کنترل می‌کنند.  
EarlyStopping بعد از ۶ epoch بدون پیشرفت، آموزش را متوقف می‌کند.  
ReduceLROnPlateau نرخ یادگیری را کاهش می‌دهد.  
ModelCheckpoint بهترین وزن‌ها را ذخیره می‌کند.  
این callbacks باعث جلوگیری از overfitting و ذخیره بهترین وزن‌ها می‌شوند.

---

# 🧩 Code Block 10
```python
history = model.fit(...)
```

### Explanation (English)
Everything we prepared is used here to train the model.  
For each batch:  
- Predict (forward pass)  
- Compute loss  
- Backpropagate gradients  
- Update weights  
Validation happens after each epoch.  
Callbacks are evaluated after each epoch.  
Verbose controls output display.

### توضیح (فارسی)
همه چیز در این بخش برای آموزش مدل ترکیب می‌شود.  
برای هر batch:  
- پیش‌بینی  
- محاسبه loss  
- محاسبه گرادیان‌ها  
- آپدیت وزن‌ها  
پس از هر epoch مدل اعتبارسنجی می‌شود.  
Callbacks در پایان هر epoch بررسی می‌شوند.  
مقدار verbose میزان جزئیات خروجی را مشخص می‌کند.

---

# 🧩 Code Block 11
```python
if os.path.exists(BEST_WEIGHTS_PATH):
    model.load_weights(BEST_WEIGHTS_PATH)
```

### Explanation (English)
We ensure the model loads best weights saved earlier.  
Weights store learned information.  
EarlyStopping already restores best weights, but this double-checks.

### توضیح (فارسی)
اطمینان حاصل می‌کنیم مدل بهترین وزن‌های ذخیره‌شده را بارگذاری کند.  
وزن‌ها محل ذخیره یادگیری مدل هستند.  
EarlyStopping این کار را انجام می‌دهد اما این بخش تأیید دوباره است.

---

# 🧩 Code Block 12
```python
test_loss, test_acc = model.evaluate(test_ds)
...
```

### Explanation (English)
Evaluate sends test batches to the model but does not update weights.  
Predict returns probabilities for each class.  
argmax extracts the class with highest probability.  
Classification report shows full metrics.  
Confusion matrix reveals mistake patterns.

### توضیح (فارسی)
Evaluate داده تست را بدون آپدیت وزن‌ها پردازش می‌کند.  
Predict احتمال هر کلاس را برمی‌گرداند.  
argmax کلاس با بیشترین احتمال را مشخص می‌کند.  
گزارش طبقه‌بندی تمام معیارها را نمایش می‌دهد.  
Confusion matrix الگوی خطاها را نشان می‌دهد.

---

# 🧩 Code Block 13
```python
plot_history(history)
```

### Explanation (English)
We visualize accuracy and loss curves.  
Training accuracy and validation accuracy should rise together.  
If training rises but validation does not = overfitting.  
If both remain low = underfitting.  
If validation is noisy = maybe batch too small.

### توضیح (فارسی)
نمودارهای دقت و خطا رسم می‌شود.  
اگر دقت آموزش بالا برود ولی اعتبارسنجی ثابت بماند → overfitting است.  
اگر هر دو پایین بمانند → underfitting است.  
اگر نمودار validation نویزی باشد → batch کوچک است یا داده کافی نیست.

---

# 🧩 Code Block 14
```python
show_predictions(x_test, y_test, y_pred)
```

### Explanation (English)
Shows random samples with predicted vs true labels.  
Allows visual inspection of mistakes.

### توضیح (فارسی)
نمونه‌های تصادفی با لیبل واقعی و پیش‌بینی‌شده نمایش داده می‌شوند.  
این کار بررسی بصری خطاهای مدل را ممکن می‌کند.

---

# 🧩 Code Block 15
```python
model.save(FULL_MODEL_PATH)
```

### Explanation (English)
Saves the full model including:  
- Weights  
- Architecture  
- Optimizer  
- Compile settings  

### توضیح (فارسی)
کل مدل ذخیره می‌شود شامل:  
- وزن‌ها  
- معماری شبکه  
- وضعیت optimizer  
- تنظیمات ساخت مدل  

---

# 🧩 Code Block 16
```python
def predict_image(img_path):
    ...
```

### Explanation (English)
Load an external image.  
Resize it to model size (32×32).  
Normalize pixel values.  
Add batch dimension.  
Predict class and confidence.  
Images are in project root folder.

### توضیح (فارسی)
یک تصویر خارجی بارگذاری می‌شود.  
به اندازه ورودی مدل (۳۲×۳۲) تغییر اندازه می‌یابد.  
نرمال‌سازی می‌شود.  
یک بعد Batch اضافه می‌شود.  
کلاس و درصد اطمینان پیش‌بینی می‌شود.  
تصاویر در ریشه پروژه قرار دارند.