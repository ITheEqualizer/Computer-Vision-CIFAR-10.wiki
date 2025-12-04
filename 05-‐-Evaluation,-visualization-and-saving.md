# 🧩 Page 5 — Evaluation, Visualization & Saving | ارزیابی، نمایش و ذخیره‌سازی مدل

---

## 🔹 Code Block 11 — Load Best Weights
```python
if os.path.exists(BEST_WEIGHTS_PATH):
    model.load_weights(BEST_WEIGHTS_PATH)
    print("Loaded best weights.")
else:
    print("Best weights file not found, therefore, using current model parameters.")
```

### Explanation (English)
Ensures model uses the best saved weights, not last epoch weights.

### توضیح (فارسی)
اطمینان حاصل می‌کند بهترین وزن‌های ذخیره‌شده بارگذاری شوند، نه وزن‌های آخرین ایپاک.

---

## 🔹 Code Block 12 — Evaluate Model
```python
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

y_pred_probs = model.predict(test_ds, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

print("Classification report:\n", classification_report(y_test, y_pred, digits=4))
cm = confusion_matrix(y_test, y_pred)
print(cm[:5, :5])
```

### Explanation (English)
- Evaluate returns loss + accuracy  
- Predict produces class probabilities  
- argmax selects predicted class  
- Classification report and confusion matrix show performance details  

### توضیح (فارسی)
- Evaluate دقت و خطا را برمی‌گرداند  
- Predict احتمال کلاس‌ها را تولید می‌کند  
- argmax کلاس نهایی را مشخص می‌کند  
- گزارش طبقه‌بندی و ماتریس سردرگمی عملکرد مدل را نمایش می‌دهند  

---

## 🔹 Code Block 13 — Plot Training Curves
```python
def plot_history(hist):
    acc = hist.history["accuracy"]
    val_acc = hist.history["val_accuracy"]
    loss = hist.history["loss"]
    val_loss = hist.history["val_loss"]

    plt.figure()
    plt.plot(acc, label="train_accuracy")
    plt.plot(val_acc, label="val_accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Accuracy over epochs")
    plt.show()

    plt.figure()
    plt.plot(loss, label="train_loss")
    plt.plot(val_loss, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss over epochs")
    plt.show()

plot_history(history)
```

### Explanation (English)
Plots accuracy and loss curves to check:
- Overfitting  
- Underfitting  
- Learning behavior  

### توضیح (فارسی)
نمودارهای دقت و خطا برای بررسی:
- overfitting  
- underfitting  
- روند یادگیری مدل  

---

## 🔹 Code Block 14 — Show Predictions
```python
class_names = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

def show_predictions(images, labels, preds, n=9):
    idxs = np.random.choice(len(images), size=n, replace=False)
    plt.figure(figsize=(10,10))
    for i, idx in enumerate(idxs):
        plt.subplot(3,3,i+1)
        plt.imshow(images[idx])
        true_c = class_names[labels[idx]]
        pred_c = class_names[preds[idx]]
        plt.title(f"T: {true_c} | P: {pred_c}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()

show_predictions(x_test, y_test, y_pred, n=9)
```

### Explanation (English)
Displays random test images with actual vs predicted label.

### توضیح (فارسی)
نمونه‌های تصادفی تست همراه با برچسب واقعی و پیش‌بینی‌شده نمایش داده می‌شوند.

---

## 🔹 Code Block 15 — Save Full Model
```python
FULL_MODEL_PATH = os.path.join(MODEL_DIR, "cnn_cifar10.keras")
model.save(FULL_MODEL_PATH)
print(f"Model saved to: {FULL_MODEL_PATH}")
```

### Explanation (English)
Saves full model structure + weights + optimizer state.

### توضیح (فارسی)
کل مدل شامل ساختار، وزن‌ها و وضعیت optimizer ذخیره می‌شود.

---

## 🔹 Code Block 16 — Predict Custom Image
```python
from tensorflow.keras.utils import load_img, img_to_array

def predict_image(img_path):
    img = load_img(img_path, target_size=input_shape[:2])
    arr = img_to_array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    probs = model.predict(arr, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    return class_names[pred_idx], float(np.max(probs))

label, conf = predict_image('img2.jpg')
print(label, conf)
```

### Explanation (English)
- Loads an external image  
- Resizes → normalizes → adds batch dimension  
- Predicts class and confidence  

### توضیح (فارسی)
- تصویر خارجی لود می‌شود  
- تغییر سایز → نرمال‌سازی → افزودن بعد batch  
- کلاس و درصد اطمینان پیش‌بینی می‌شود  