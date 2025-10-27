# 🧠 Computer Vision Project Wiki | ویکی پروژه بینایی ماشین

This document explains the training notebook step-by-step, showing the code and commentary in both English and Persian.

این سند، نوت‌بوک آموزشی پروژه را مرحله‌به‌مرحله توضیح می‌دهد و هر بخش از کد را همراه با توضیح انگلیسی و فارسی نمایش می‌دهد.

### 🧩 Code Block 1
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


---
### 🧩 Code Block 2
```python
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

print(tf.__version__)
```

**Explanation (English):** We prevent the code to be generated randomly in order to have the same result each time we run the code. This used for Numpy. This is used for Tensorflow. Making sure everything is loaded.

**توضیح (فارسی):** We prevent the code to be generated randomly in order to have the same result each time we run the code. This used for Numpy. This is used for Tensorflow. Making sure everything is loaded.


---
### 🧩 Code Block 3
```python
BATCH_SIZE = 64
EPOCHS = 30
LR = 1e-3

MODEL_DIR = "saved_model"
BEST_WEIGHTS_PATH = os.path.join(MODEL_DIR, 'best_weights.weights.h5')
os.makedirs(MODEL_DIR, exist_ok=True)
```

**Explanation (English):** We keep this at 64 in order to have a balance between CPU and GPU, note that 64 is still considered to be large. Number of times we try to re-train the model over the train data we have. Usual learning rate start point for ADAM. This is a folder which we will save the trained model inside. We save best weights in order to use them again. We will try to create the folder and if it existed already, we wont have errors.

**توضیح (فارسی):** We keep this at 64 in order to have a balance between CPU and GPU, note that 64 is still considered to be large. Number of times we try to re-train the model over the train data we have. Usual learning rate start point for ADAM. This is a folder which we will save the trained model inside. We save best weights in order to use them again. We will try to create the folder and if it existed already, we wont have errors.


---
### 🧩 Code Block 4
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

**Explanation (English):** We load the CIFAR-10 dataset from Keras. We have 10 items in the dataset hence why we enter 10 as we will have 10 classes and outcomes. This is the image size (32x32), with 3 channels: height - width - color (3 channels since it's not B&W). We noremalize the data and make sure it remains float by adding .0 since we don't want rounded numbers. We make the data from 2D to 1D, in other words we flatten them from [1] which has 2 dimentions, after this, it will be 1 instead of [1]. We check the shapes to be sure everything is fine.

**توضیح (فارسی):** We load the CIFAR-10 dataset from Keras. We have 10 items in the dataset hence why we enter 10 as we will have 10 classes and outcomes. This is the image size (32x32), with 3 channels: height - width - color (3 channels since it's not B&W). We noremalize the data and make sure it remains float by adding .0 since we don't want rounded numbers. We make the data from 2D to 1D, in other words we flatten them from [1] which has 2 dimentions, after this, it will be 1 instead of [1]. We check the shapes to be sure everything is fine.


---
### 🧩 Code Block 5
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

**Explanation (English):** This part is mainly for overfitting prevention since we have only 50,000 samples. Therefore, after each train, we change the picture slightly so the model learns that the content of the picture is important rather than the pixels. We create a layer which acts as a filter which randomly changes something in the picture. This will add a section to summary method since we can track the augmentation part. Numbers of parameters are 0 because they don't learn anything and change the picture only.

**توضیح (فارسی):** This part is mainly for overfitting prevention since we have only 50,000 samples. Therefore, after each train, we change the picture slightly so the model learns that the content of the picture is important rather than the pixels. We create a layer which acts as a filter which randomly changes something in the picture. This will add a section to summary method since we can track the augmentation part. Numbers of parameters are 0 because they don't learn anything and change the picture only.


---
### 🧩 Code Block 6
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

**Explanation (English):** This is the input of our NN, which is (32, 32, 3). We apply this filter randomly while training only. First layer which extracts basic details. We apply 32 filters with the size of 3x3, with padding we keep the HW the same on both training and output. We normalize each batch which is 32 here. This makes the negative values zero and makes it non-linear. This layer catches more detiled aspects such as edges, etc. We reduce the size from 32x32 to 16x16 in order to reduce the training time and also focus on more important aspects of the picture. We prevent overfitting by disabling 25% of neurons. In this block, we increase the filters from 32 to 64 in order to identify more complex patters such as harmony of items, etc. Since this layer is deeper, we disble 35% now to prevent overfitting. Extracting deep and complex features, for example telling apart car from wheels or legs from cat. Again more dropout to prevent overfitting. The output which is (H, W, C) will be converted to an 1D vector which includes every extracted detail. A fully connected NN with 256 neurons, here the model learns which features are the best to identify the class of the given object, the number of neurons must be something which prevents boh under and overfitting. We normalize the output of each nueron to keep them in the ideal area with variance of 1 and the average to 0. We make the model non-linear so it can learn complex connection between features. We disable 50% of the neurons in order to make sure we don't rely on a specefic feature. This activation function will return the class of the image, we have 10 neurons since we have 10 diffrent classes. This will connect the input and output neurons to have a complete model, the name is just for summary method. We create the NN model which we just made. This shows the NN structure, number of parameters which is the amount of samples the model learns during training phase and also the shape of each layer. You can see as we go down and the nuber of filters are increasing, we have more parameters.

**توضیح (فارسی):** This is the input of our NN, which is (32, 32, 3). We apply this filter randomly while training only. First layer which extracts basic details. We apply 32 filters with the size of 3x3, with padding we keep the HW the same on both training and output. We normalize each batch which is 32 here. This makes the negative values zero and makes it non-linear. This layer catches more detiled aspects such as edges, etc. We reduce the size from 32x32 to 16x16 in order to reduce the training time and also focus on more important aspects of the picture. We prevent overfitting by disabling 25% of neurons. In this block, we increase the filters from 32 to 64 in order to identify more complex patters such as harmony of items, etc. Since this layer is deeper, we disble 35% now to prevent overfitting. Extracting deep and complex features, for example telling apart car from wheels or legs from cat. Again more dropout to prevent overfitting. The output which is (H, W, C) will be converted to an 1D vector which includes every extracted detail. A fully connected NN with 256 neurons, here the model learns which features are the best to identify the class of the given object, the number of neurons must be something which prevents boh under and overfitting. We normalize the output of each nueron to keep them in the ideal area with variance of 1 and the average to 0. We make the model non-linear so it can learn complex connection between features. We disable 50% of the neurons in order to make sure we don't rely on a specefic feature. This activation function will return the class of the image, we have 10 neurons since we have 10 diffrent classes. This will connect the input and output neurons to have a complete model, the name is just for summary method. We create the NN model which we just made. This shows the NN structure, number of parameters which is the amount of samples the model learns during training phase and also the shape of each layer. You can see as we go down and the nuber of filters are increasing, we have more parameters.


---
### 🧩 Code Block 7
```python
model.compile(
    optimizer = keras.optimizers.Adam(LR),
    loss = keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)
```

**Explanation (English):** Here we set the settings for training phase of our model. This is the brain of our model which updates the weights based on loss. This part helps optimizer to update the weights to get the correct class, we use Sparse since the model returns a simple number such as 5 rather than (0, 0, 0, 0, 1, 0 ,0 ,0 ,0, 0) which in this case we would use CategoricalCrossEntropy if it was one-hot encoding. This line will report the performance during the training, this part only shows us the performance and doesn't affect the training process

**توضیح (فارسی):** Here we set the settings for training phase of our model. This is the brain of our model which updates the weights based on loss. This part helps optimizer to update the weights to get the correct class, we use Sparse since the model returns a simple number such as 5 rather than (0, 0, 0, 0, 1, 0 ,0 ,0 ,0, 0) which in this case we would use CategoricalCrossEntropy if it was one-hot encoding. This line will report the performance during the training, this part only shows us the performance and doesn't affect the training process


---
### 🧩 Code Block 8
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

**Explanation (English):** We keep 10% of the training data for validation. This multiplies the total amount of data we have which is 50,000 here by the ratio, therefore, we get 5,000. The first 5000 pictures for validation during the training after each epoch. The rest of the images which are 45,000 and we use this to train the model. Note that we still have x_test which is 10,000. We convert the numpy data to tensorflow dataset which is more optimal. Shuffle will randomize the data during each epoch in order to prevent for example all of the cat images to enter the NN at the same time, here we save 40,000 images in each shuffle. The batch will group the images in smaller mini-training steps in order to prevent the model from seeing everything a the same time hence it is faster. We prefetch in order to prepare the next batch while the current one is being trained in order to prevent the GPU from being idle and autotune will allow TF to set the best value for amount of prefetched data. THE ORDER OF THE ACTIONS WE DID IS IMPORTANT! We do not need shuffle for test and validation since order is not important since have passed the training. We only apply batch and prefeth for speed and performance reasons. This returns the number batches in each dataset.

**توضیح (فارسی):** We keep 10% of the training data for validation. This multiplies the total amount of data we have which is 50,000 here by the ratio, therefore, we get 5,000. The first 5000 pictures for validation during the training after each epoch. The rest of the images which are 45,000 and we use this to train the model. Note that we still have x_test which is 10,000. We convert the numpy data to tensorflow dataset which is more optimal. Shuffle will randomize the data during each epoch in order to prevent for example all of the cat images to enter the NN at the same time, here we save 40,000 images in each shuffle. The batch will group the images in smaller mini-training steps in order to prevent the model from seeing everything a the same time hence it is faster. We prefetch in order to prepare the next batch while the current one is being trained in order to prevent the GPU from being idle and autotune will allow TF to set the best value for amount of prefetched data. THE ORDER OF THE ACTIONS WE DID IS IMPORTANT! We do not need shuffle for test and validation since order is not important since have passed the training. We only apply batch and prefeth for speed and performance reasons. This returns the number batches in each dataset.


---
### 🧩 Code Block 9
```python
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
    ModelCheckpoint(BEST_WEIGHTS_PATH, monitor='val_accuracy', save_best_only=True, save_weights_only=True)
]
```

**Explanation (English):** With callbacks, we manage and optimize the traing behavior of the model. They can be executed after certain time for example after each epoch and change things such as LR or stop the training. This stops the training process if the model doesn't improve performance on validation ds after 6 epochs, this is in order to prevent overfitting. This will reduce the LR in case the model can't improve loss after 3 epochs. This saves the best trained model based on the defined qualities during the training phase The callbacks above will: Prevent overfitting Get the model to best weights Save the best weights

**توضیح (فارسی):** With callbacks, we manage and optimize the traing behavior of the model. They can be executed after certain time for example after each epoch and change things such as LR or stop the training. This stops the training process if the model doesn't improve performance on validation ds after 6 epochs, this is in order to prevent overfitting. This will reduce the LR in case the model can't improve loss after 3 epochs. This saves the best trained model based on the defined qualities during the training phase The callbacks above will: Prevent overfitting Get the model to best weights Save the best weights


---
### 🧩 Code Block 10
```python
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=2
)
```

**Explanation (English):** In this part, everything we prepared will be mixed together in order to train the model. This is the training dataset which we made, for each batch: It predicts (forward pass), calculates loss, calculates the gradians (backpropagation), updates weights using optimizer. We validate the model after each epoch with validation data. Number of total epochs but may stop earlier due to callbacks. Callbacks will be checked after each epoch. The amount of data we want to see about each epoch, 0 is disabled, 1 is with progress bar, 2 is detailed version.

**توضیح (فارسی):** In this part, everything we prepared will be mixed together in order to train the model. This is the training dataset which we made, for each batch: It predicts (forward pass), calculates loss, calculates the gradians (backpropagation), updates weights using optimizer. We validate the model after each epoch with validation data. Number of total epochs but may stop earlier due to callbacks. Callbacks will be checked after each epoch. The amount of data we want to see about each epoch, 0 is disabled, 1 is with progress bar, 2 is detailed version.


---
### 🧩 Code Block 11
```python
if os.path.exists(BEST_WEIGHTS_PATH):
    model.load_weights(BEST_WEIGHTS_PATH)
    print("Loaded best weights.")
else:
    print("Best weights file not found, therefore, using current model parameters.")
```

**Explanation (English):** Here we make sure that the model uses best weights rather than the random weights of the last epoch. The weights are the exact number which the model actually learns and the learning is stored in them. The best weights are being saved via callbacks. We load weights since we only stored them and we didn't save the model itself. Note that in EarlyStopping we defined restore_best_weights as True, therefre, the model loads the best weights automatically after the final epoch and this cell is to make sure everything is fine.

**توضیح (فارسی):** Here we make sure that the model uses best weights rather than the random weights of the last epoch. The weights are the exact number which the model actually learns and the learning is stored in them. The best weights are being saved via callbacks. We load weights since we only stored them and we didn't save the model itself. Note that in EarlyStopping we defined restore_best_weights as True, therefre, the model loads the best weights automatically after the final epoch and this cell is to make sure everything is fine.


---
### 🧩 Code Block 12
```python
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

y_pred_probs = model.predict(test_ds, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

print("Classification report:\n", classification_report(y_test, y_pred, digits=4))
cm = confusion_matrix(y_test, y_pred)
print(cm[:5, :5])
```

**Explanation (English):** The evaluate function sends the dataset batch by batch to the model just like fit but it doesn't update the weights and returns the ouput only. This method the class of each test subject, since we have 10 classes, it returns 10 diffrent classes. We only store the number of the class with highest probability, for example [3, 2, 5, ...] Full detailed report using sklearn, we use y_test instead of test_ds since classification_report needs a simple array. This is to see where the model is making mistakes.

**توضیح (فارسی):** The evaluate function sends the dataset batch by batch to the model just like fit but it doesn't update the weights and returns the ouput only. This method the class of each test subject, since we have 10 classes, it returns 10 diffrent classes. We only store the number of the class with highest probability, for example [3, 2, 5, ...] Full detailed report using sklearn, we use y_test instead of test_ds since classification_report needs a simple array. This is to see where the model is making mistakes.


---
### 🧩 Code Block 13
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

**Explanation (English):** Here we visualize the performance to check whether the model is well-trained or not. History method stores full details regarding the trining phase during each epoch. Accuracy of the training set. Accuracy of the validation set. Loss of the training set. Loss of the validation set. This is matplotlib. This is matplotlib. This is the model we have trained, it's the name. What we want is both lines going up together for accuracy and down for loss. If the train accuracy goes up while validation accuracy goes down or remains the same, it means we have overfitting. If the train loss goes down while validation accuracy goes up or remains the same, it means we have overfitting. If the loss doesn't change, we need a new LR. If both accuracies are low, we have underfit. If we have too much noise in validation, the batch size might be small or validation data might not be enough.

**توضیح (فارسی):** Here we visualize the performance to check whether the model is well-trained or not. History method stores full details regarding the trining phase during each epoch. Accuracy of the training set. Accuracy of the validation set. Loss of the training set. Loss of the validation set. This is matplotlib. This is matplotlib. This is the model we have trained, it's the name. What we want is both lines going up together for accuracy and down for loss. If the train accuracy goes up while validation accuracy goes down or remains the same, it means we have overfitting. If the train loss goes down while validation accuracy goes up or remains the same, it means we have overfitting. If the loss doesn't change, we need a new LR. If both accuracies are low, we have underfit. If we have too much noise in validation, the batch size might be small or validation data might not be enough.


---
### 🧩 Code Block 14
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

**Explanation (English):** Here we see couple of test samples and the output of the model to see the prdiction. Here we see by our own eyes where the model made a mistake rather than just seeing the numbers. The actual class of the picture. The predicted class of the picture.

**توضیح (فارسی):** Here we see couple of test samples and the output of the model to see the prdiction. Here we see by our own eyes where the model made a mistake rather than just seeing the numbers. The actual class of the picture. The predicted class of the picture.


---
### 🧩 Code Block 15
```python
FULL_MODEL_PATH = os.path.join(MODEL_DIR, "cnn_cifar10.keras")
model.save(FULL_MODEL_PATH)
print(f"Model saved to: {FULL_MODEL_PATH}")
```

**Explanation (English):** We save the full model rather than only the weights. This includes the weights, the NN architecture, optimizer and class compile settings.

**توضیح (فارسی):** We save the full model rather than only the weights. This includes the weights, the NN architecture, optimizer and class compile settings.


---
### 🧩 Code Block 16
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

**Explanation (English):** Here we test the model on our own picture to see the results. load_img: Reads the image and returns it as PIL image. img_to_array: Converts the image to a Numpy array. We resize the image to expected size of the model which is 32x32 here. We normalize the data and make sure they are float so they are not rounded. We add a batch since the model is expecting a batch so we convert (32, 32, 3) to (1, 32, 32, 3) since we only have 1 image but keras still needs the batch number. This will return the class of the given image since the last layer had softmax activator. We get the class with highest chance. The images are in the root folder of the project.

**توضیح (فارسی):** Here we test the model on our own picture to see the results. load_img: Reads the image and returns it as PIL image. img_to_array: Converts the image to a Numpy array. We resize the image to expected size of the model which is 32x32 here. We normalize the data and make sure they are float so they are not rounded. We add a batch since the model is expecting a batch so we convert (32, 32, 3) to (1, 32, 32, 3) since we only have 1 image but keras still needs the batch number. This will return the class of the given image since the last layer had softmax activator. We get the class with highest chance. The images are in the root folder of the project.