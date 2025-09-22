import matplotlib.pyplot as plt
import numpy as np
from collections import Counter


def show_sample_images(dataset, class_names, num_images=9):
    plt.figure(figsize=(12, 12))
    for images, labels in dataset.take(1):
        for i in range(num_images):
            ax = plt.subplot(3, 3, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            plt.title(class_names[labels[i]])
            plt.axis("off")
    plt.tight_layout()
    plt.show()


def plot_training_curves(history):

    history_dict = history.history
    epochs = range(1, len(history_dict["accuracy"]) + 1)

    plt.figure(figsize=(14, 5))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history_dict["accuracy"], label="train_acc")
    plt.plot(epochs, history_dict["val_accuracy"], label="val_acc")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history_dict["loss"], label="train_loss")
    plt.plot(epochs, history_dict["val_loss"], label="val_loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()


def analyze_misclassifications(
    class_name, y_true, y_pred, class_names, test_ds, num_images=9
):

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
    for i, idx in enumerate(misclassified_idx[:num_images]):
        image, true_label = test_images[idx]
        pred_label = y_pred[idx]

        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(image.astype("uint8"))
        plt.title(f"True: {class_names[true_label]}\nPred: {class_names[pred_label]}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def main():
    pass


if __name__ == "__main__":
    main()
