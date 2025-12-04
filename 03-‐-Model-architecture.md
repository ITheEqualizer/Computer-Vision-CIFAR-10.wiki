# 🧩 Page 3 — Model Architecture | معماری مدل

---

## 🔹 Code Block 6 — Full CNN Model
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
This CNN consists of:
- 3 convolution blocks with increasing filters: 32 → 64 → 128  
- Each block: Conv → BatchNorm → ReLU → Conv → BatchNorm → ReLU → MaxPool → Dropout  
- Flatten to convert CNN output into vector  
- Dense(256) fully connected layer  
- Dropout(0.5) to prevent overfitting  
- Final softmax layer outputs 10 classes  

### توضیح (فارسی)
این مدل شامل:
- سه بلوک کانولوشن با فیلترهای افزایشی ۳۲ → ۶۴ → ۱۲۸  
- هر بلوک شامل Conv → BatchNorm → ReLU → Conv → BatchNorm → ReLU → MaxPool → Dropout  
- Flatten برای تبدیل خروجی سه‌بعدی به یک بردار  
- لایه Dense(256) برای یادگیری ویژگی‌های سطح بالا  
- Dropout(0.5) برای جلوگیری از overfitting  
- لایه Softmax با ۱۰ کلاس خروجی  