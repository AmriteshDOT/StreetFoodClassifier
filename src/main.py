from data_prep import prepare_data
from visualize import (
    show_sample_images,
    build_augmentation,
    show_augmented,
    plot_training_curves_seaborn,
)
from cnn_train import train_basic_cnn
from mobilenet_optuna import run_mobilenet_pipeline


def main():
    train_ds, val_ds, test_ds, class_names = prepare_data()
    show_sample_images(train_ds, class_names)
    data_augmentation = build_augmentation()
    show_augmented(train_ds, data_augmentation)
    model, history, test_ds = train_basic_cnn(train_ds, val_ds, test_ds, class_names)
    plot_training_curves_seaborn(history)
    run_mobilenet_pipeline()


if __name__ == "__main__":
    main()
