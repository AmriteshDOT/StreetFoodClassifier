import tensorflow as tf
import tensorflow_hub as hub
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import optuna
import numpy as np

def run_mobilenet_pipeline():
    data_dir = " dataset"
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    SEED = 42

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
    )

    class_names = train_ds.class_names
    NUM_CLASSES = len(class_names)

    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ]
    )

    def build_mobilenet_head(trial):
        backbone = MobileNetV2(
            include_top=False, weights="imagenet", input_shape=IMG_SIZE + (3,)
        )
        backbone.trainable = False

        inputs = Input(shape=IMG_SIZE + (3,))
        x = data_augmentation(inputs)
        x = layers.Lambda(preprocess_input)(x)
        x = backbone(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)

        dropout_rate = trial.suggest_uniform("dropout_rate", 0.2, 0.6)
        head_units = trial.suggest_categorical("head_units", [64, 128, 256])
        lr = trial.suggest_loguniform("learning_rate", 1e-5, 1e-3)

        x = layers.Dropout(dropout_rate)(x)
        x = layers.Dense(head_units, activation="relu")(x)
        x = layers.Dropout(dropout_rate)(x)
        outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

        model = Model(inputs, outputs)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def objective(trial):
        model = build_mobilenet_head(trial)
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=5,
            callbacks=[EarlyStopping(monitor="val_accuracy", patience=2)],
            verbose=0,
        )
        return max(history.history["val_accuracy"])

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=200)
    best_params = study.best_trial.params
    print("Best hyperparameters:", best_params)

    backbone = MobileNetV2(
        include_top=False, weights="imagenet", input_shape=IMG_SIZE + (3,)
    )
    backbone.trainable = False

    inputs = Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs)
    x = layers.Lambda(preprocess_input)(x)
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(best_params["dropout_rate"])(x)
    x = layers.Dense(best_params["head_units"], activation="relu")(x)
    x = layers.Dropout(best_params["dropout_rate"])(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=best_params["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    early_stopping = EarlyStopping(
        monitor="val_accuracy", patience=3, restore_best_weights=True
    )
    checkpoint = ModelCheckpoint(
        "best_mobilenet_head.h5", monitor="val_accuracy", save_best_only=True, verbose=1
    )

    model.fit(
        train_ds, validation_data=val_ds, epochs=10, callbacks=[early_stopping, checkpoint]
    )

    for layer in backbone.layers[-20:]:
        layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        train_ds, validation_data=val_ds, epochs=10, callbacks=[early_stopping, checkpoint]
    )

    model.load_weights("best_mobilenet_head.h5")
    val_loss, val_acc = model.evaluate(val_ds)
    print(f"Val accuracy: {val_acc:.4f}")

    plt.figure(figsize=(10, 10))
    for images, labels in val_ds.take(1):
        preds = model.predict(images)
        pred_classes = np.argmax(preds, axis=1)
        for i in range(9):
            ax = plt.subplot(3, 3, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            true_name = class_names[labels[i]]
            pred_name = class_names[pred_classes[i]]
            plt.title(f"T: {true_name}\nP: {pred_name}")
            plt.axis("off")
        break
    plt.tight_layout()
    plt.show()
