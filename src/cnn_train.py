# train_basic_cnn_module.py
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import data_prep

data_augmentation = tf.keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ]
)


def train_basic_cnn(train_ds, val_ds, test_ds, num_classes):
    model = models.Sequential(
        [
            data_augmentation,
            layers.Rescaling(1.0 / 255),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.3),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )

    model.summary()

    early_stopping = EarlyStopping(
        monitor="val_accuracy", patience=3, restore_best_weights=True
    )

    checkpoint = ModelCheckpoint(
        "best_model.h5", monitor="val_accuracy", save_best_only=True, verbose=1
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=30,
        callbacks=[early_stopping, checkpoint],
    )

    return model, history, test_ds


def main():
    train_ds, val_ds, test_ds, class_names = data_prep.prepare_data()
    num_classes = 20
    model, history, test_ds = train_basic_cnn(train_ds, val_ds, test_ds, num_classes)


if __name__ == "__main__":
    main()
