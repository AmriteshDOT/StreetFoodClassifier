# mobilenet_pipeline.py
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import optuna
import numpy as np
import matplotlib.pyplot as plt


# ---------------- Data augmentation (global)
data_augmentation = tf.keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ]
)


def load_datasets(data_dir="dataset", img_size=(224, 224), batch_size=32, seed=42):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
    )

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    class_names = train_ds.class_names
    return train_ds, val_ds, class_names


def build_mobilenet_head(trial, img_size=(224, 224), num_classes=10):
    backbone = MobileNetV2(include_top=False, weights="imagenet", input_shape=img_size + (3,))
    backbone.trainable = False

    inputs = Input(shape=img_size + (3,))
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
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_optuna(train_ds, val_ds, num_classes, n_trials=20):
    def objective(trial):
        model = build_mobilenet_head(trial, num_classes=num_classes)
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=5,
            callbacks=[EarlyStopping(monitor="val_accuracy", patience=2)],
            verbose=0,
        )
        return max(history.history["val_accuracy"])

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    return study.best_trial.params


def build_final_model(best_params, img_size=(224, 224), num_classes=10):
    backbone = MobileNetV2(include_top=False, weights="imagenet", input_shape=img_size + (3,))
    backbone.trainable = False

    inputs = Input(shape=img_size + (3,))
    x = data_augmentation(inputs)
    x = layers.Lambda(preprocess_input)(x)
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(best_params["dropout_rate"])(x)
    x = layers.Dense(best_params["head_units"], activation="relu")(x)
    x = layers.Dropout(best_params["dropout_rate"])(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=best_params["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, backbone


def fine_tune_model(model, backbone, train_ds, val_ds, epochs_head=10, epochs_finetune=10):
    early_stopping = EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
    checkpoint = ModelCheckpoint("best_mobilenet_head.h5", monitor="val_accuracy", save_best_only=True, verbose=1)

    # Train head
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, callbacks=[early_stopping, checkpoint])

    fine_tune_at = 120 # of 157
    for layer in model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(train_ds, validation_data=val_ds, epochs=epochs_finetune, callbacks=[early_stopping, checkpoint])
    model.load_weights("best_mobilenet_head.h5")
    return model


def visualize_predictions(model, val_ds, class_names):
    import matplotlib.pyplot as plt
    import numpy as np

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


def main():
    train_ds, val_ds, class_names = load_datasets()
    num_classes = len(class_names)

    best_params = run_optuna(train_ds, val_ds, num_classes)
    model, backbone = build_final_model(best_params, num_classes=num_classes)
    model = fine_tune_model(model, backbone, train_ds, val_ds)
    visualize_predictions(model, val_ds, class_names)


if __name__ == "__main__":
    main()
