# 🧩 Page 4 — Training Configuration & Execution | پیکربندی و اجرای آموزش

---

## 🔹 Code Block 7 — Compile Model
```python
model.compile(
    optimizer = keras.optimizers.Adam(LR),
    loss = keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)
```

### Explanation (English)
- Adam optimizer adjusts weights.  
- SparseCategoricalCrossentropy used because labels are integers.  
- Accuracy metric monitors performance.

### توضیح (فارسی)
- Adam وزن‌ها را به‌روزرسانی می‌کند.  
- چون لیبل‌ها عددی هستند از SparseCategoricalCrossentropy استفاده می‌شود.  
- Accuracy عملکرد مدل را نمایش می‌دهد.

---

## 🔹 Code Block 8 — Train/Val/Test Datasets
```python
val_ratio = 0.1
val_size = int(x_train.shape[0] * val_ratio)

x_val, y_val = x_train[:val_size], y_train[:val_size]
x_trn, y_trn = x_train[val_size:], y_train[val_size:]

train_ds = tf.data.Dataset.from_tensor_slices((x_trn, y_trn)).shuffle(40000, seed=SEED).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(batch_size=BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

print(len(list(train_ds)), len(list(val_ds)), len(list(test_ds)))
```

### Explanation (English)
- 10% validation split  
- Shuffle improves randomness  
- Batching speeds up training  
- Prefetch avoids GPU idle time  

### توضیح (فارسی)
- ۱۰ درصد داده‌ها برای اعتبارسنجی جدا می‌شوند  
- Shuffle داده‌ها را تصادفی می‌کند  
- Batch سرعت آموزش را افزایش می‌دهد  
- Prefetch از بیکار ماندن GPU جلوگیری می‌کند  

---

## 🔹 Code Block 9 — Callbacks
```python
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
    ModelCheckpoint(BEST_WEIGHTS_PATH, monitor='val_accuracy', save_best_only=True, save_weights_only=True)
]
```

### Explanation (English)
- EarlyStopping stops training when no improvement  
- ReduceLROnPlateau lowers LR when needed  
- ModelCheckpoint saves the best weights  

### توضیح (فارسی)
- EarlyStopping هنگام نبود پیشرفت آموزش را متوقف می‌کند  
- ReduceLROnPlateau نرخ یادگیری را کم می‌کند  
- ModelCheckpoint بهترین وزن‌ها را ذخیره می‌کند  

---

## 🔹 Code Block 10 — Train Model
```python
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=2
)
```

### Explanation (English)
This begins training:
- Each batch → forward pass → loss → backprop → weight update  
- Validation happens after each epoch  
- Callbacks run each epoch  

### توضیح (فارسی)
آموزش مدل از اینجا آغاز می‌شود:
- هر Batch → پیش‌بینی → محاسبه خطا → بک‌پراپ → آپدیت وزن‌ها  
- اعتبارسنجی پس از هر epoch  
- Callbacks در پایان هر epoch اجرا می‌شود