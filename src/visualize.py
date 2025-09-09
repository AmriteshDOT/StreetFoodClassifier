import matplotlib.pyplot as plt
from tensorflow.keras import layers
import numpy as np


def show_sample_images(train_ds, class_names):
    plt.figure(figsize=(12, 12))
    for images, labels in train_ds.take(1):
        for i in range(9):
            ax = plt.subplot(3, 3, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            plt.title(class_names[labels[i]])
            plt.axis("off")


def build_augmentation():
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ]
    )
    return data_augmentation


def show_augmented(train_ds, data_augmentation):
    plt.figure(figsize=(10, 10))
    for images, _ in train_ds.take(1):
        for i in range(9):
            augmented_img = data_augmentation(images)[i].numpy().astype("uint8")
            ax = plt.subplot(3, 3, i + 1)
            plt.imshow(augmented_img)
            plt.axis("off")
        break


def plot_training_curves_seaborn(history):
    import pandas as pd
    import seaborn as sns

    history_dict = history.history
    epochs = range(1, len(history_dict["accuracy"]) + 1)

    df = pd.DataFrame(
        {
            "epoch": list(epochs) * 4,
            "value": history_dict["accuracy"]
            + history_dict["val_accuracy"]
            + history_dict["loss"]
            + history_dict["val_loss"],
            "metric": ["train_acc"] * len(epochs)
            + ["val_acc"] * len(epochs)
            + ["train_loss"] * len(epochs)
            + ["val_loss"] * len(epochs),
        }
    )

    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    sns.lineplot(
        data=df[df.metric.isin(["train_acc", "val_acc"])],
        x="epoch",
        y="value",
        hue="metric",
    )
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.subplot(1, 2, 2)
    sns.lineplot(
        data=df[df.metric.isin(["train_loss", "val_loss"])],
        x="epoch",
        y="value",
        hue="metric",
    )
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.show()


def analyze_misclassifications_for_class(
    class_name, y_true, y_pred, class_names, test_ds, num_images_to_show=9
):
    from collections import Counter
    import matplotlib.pyplot as plt
    import numpy as np

    class_idx = class_names.index(class_name)
    class_samples_idx = np.where(y_true == class_idx)[0]
    misclassified_idx = [i for i in class_samples_idx if y_pred[i] != class_idx]
    misclassified_preds = [y_pred[i] for i in misclassified_idx]
    misclass_counts = Counter(misclassified_preds)

    print(f"Misclassification of '{class_name}' into other classes:")
    for pred_class_idx, count in misclass_counts.most_common():
        print(f"  {class_names[pred_class_idx]}: {count} times")

    test_images = list(test_ds.unbatch().as_numpy_iterator())

    plt.figure(figsize=(12, 12))
    for i, idx in enumerate(misclassified_idx[:num_images_to_show]):
        image, true_label = test_images[idx]
        pred_label = y_pred[idx]

        plt.subplot(3, 3, i + 1)
        plt.imshow(image.astype("uint8"))
        plt.title(f"True: {class_names[true_label]}\nPred: {class_names[pred_label]}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()
