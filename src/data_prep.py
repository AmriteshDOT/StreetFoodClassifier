import tensorflow as tf
import numpy as np


def prepare_data():
    data_dir = "dataset"
    img_size = (180, 180)
    batch_size = 32
    seed = 42
    train_val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
    )
    class_names = train_val_ds.class_names

    train_size = int(0.8 * len(train_val_ds))

    train_ds = train_val_ds.take(train_size)
    val_ds = train_val_ds.skip(train_size)
    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)
    return train_ds, val_ds, test_ds, class_names


def main():
    train_ds, val_ds, test_ds, classes = prepare_data()
    # print(classes)
    # print("Train:", len(train_ds), "Val:", len(val_ds), "Test:", len(test_ds))


if __name__ == "__main__":
    main()
