from __future__ import annotations

from typing import TYPE_CHECKING

from birdnet_analyzer.config import DEFAULT_ACOUSTIC_MODEL_VERSION, TRAIN_EPOCHS

if TYPE_CHECKING:
    from birdnet.globals import ACOUSTIC_MODEL_VERSIONS

    from birdnet_analyzer.config import (
        AUTOTUNE_METRICS,
        SAMPLE_CROP_MODES,
        TRAINED_MODEL_OUTPUT_FORMATS,
        TRAINED_MODEL_SAVE_MODES,
        UPSAMPLING_MODES,
    )


def train(
    audio_input: str,
    output: str = "checkpoints/custom/Custom_Classifier",
    test_data: str | None = None,
    *,
    crop_mode: SAMPLE_CROP_MODES = "center",
    overlap: float = 0.0,
    epochs: int = TRAIN_EPOCHS,
    batch_size: int = 32,
    val_split: float = 0.2,
    learning_rate: float | None = None,
    use_focal_loss: bool = False,
    focal_loss_gamma: float = 2.0,
    focal_loss_alpha: float = 0.25,
    hidden_units: int = 0,
    dropout: float = 0.0,
    label_smoothing: bool = False,
    mixup: bool = False,
    upsampling_ratio: float = 0.0,
    upsampling_mode: UPSAMPLING_MODES = "repeat",
    model_formats: list[TRAINED_MODEL_OUTPUT_FORMATS]
    | TRAINED_MODEL_OUTPUT_FORMATS = "tflite",
    model_save_mode: TRAINED_MODEL_SAVE_MODES = "replace",
    save_cache_to: str | None = None,
    threads: int = 1,
    fmin: float = 0.0,
    fmax: float = 15000.0,
    audio_speed: float = 1.0,
    autotune: bool = False,
    autotune_trials: int = 50,
    autotune_n_repeats: int = 1,
    autotune_n_splits: int = 1,
    autotune_metric: AUTOTUNE_METRICS = "val_AUPRC",
    birdnet: ACOUSTIC_MODEL_VERSIONS = DEFAULT_ACOUSTIC_MODEL_VERSION,  # ty:ignore[invalid-parameter-default]
    device: str = "CPU",
):
    """
    Trains a custom classifier model using the BirdNET-Analyzer framework.

    The classifier is trained on the CPU, and TensorFlow in the calling process uses no
    GPU afterwards either. ``device`` only chooses where the data is embedded.
    Args:
        audio_input (str): Path to the training data directory or path to a cache file
                           ("train_cache.npz" for example).
        birdnet (Literal["2.4", "3.0"], optional): The BirdNET version to train on. Its
            embeddings are the classifier's input, so the classifier only works with
            that version. A cache file keeps the version it was embedded with.
            Defaults to the newest version.
        test_data (str, optional): Path to the test data directory, only used to
                                   evaluate the trained classifier. Defaults to None.
        output (str, optional): Path to save the trained model.
                                Defaults to "checkpoints/custom/Custom_Classifier".
        crop_mode (Literal["center", "first", "segments", "smart"], optional): Mode for
            cropping audio samples. Defaults to "center".
        overlap (float, optional): Overlap of the segments in seconds for the
            "segments" and "smart" crop modes. Defaults to 0.0.
        epochs (int, optional): Number of training epochs. Defaults to 50.
        batch_size (int, optional): Batch size for training. Defaults to 32.
        val_split (float, optional): Fraction of each class's training files to use
            for validation; all segments of a file stay on the same side.
            Defaults to 0.2.
        learning_rate (float, optional): Learning rate for the optimizer. Defaults
            to the one measured for the base model: 0.1 for BirdNET 3.0, 0.01 for 2.4.
        use_focal_loss (bool, optional): Whether to use focal loss for training.
                                         Defaults to False.
        focal_loss_gamma (float, optional): Gamma parameter for focal loss.
                                            Defaults to 2.0.
        focal_loss_alpha (float, optional): Alpha parameter for focal loss.
                                            Defaults to 0.25.
        hidden_units (int, optional): Number of hidden units in the model. Defaults to 0
        dropout (float, optional): Dropout rate for regularization. Defaults to 0.0.
        label_smoothing (bool, optional): Whether to use label smoothing.
                                          Defaults to False.
        mixup (bool, optional): Whether to use mixup data augmentation.
                                Defaults to False.
        upsampling_ratio (float, optional): Ratio for upsampling underrepresented
                                            classes. Defaults to 0.0.
        upsampling_mode (Literal["repeat", "linear", "mean", "smote"], optional):
            Mode for upsampling. Defaults to "repeat".
        model_formats (list[Literal["tflite", "raven", "detached"]] | str, optional):
            One or more formats to save the trained model; "detached" is the
            classifier alone, taking embeddings. Defaults to "tflite".
        model_save_mode (Literal["replace", "append"], optional): Save mode for the
            model. Defaults to "replace".
        save_cache_to (str | None, optional): Path to save the cache file.
                                              Defaults to None.
        threads (int, optional): Number of CPU threads to use. Defaults to 1.
        fmin (float, optional): Minimum frequency for bandpass filtering.
                                Defaults to 0.0.
        fmax (float, optional): Maximum frequency for bandpass filtering.
                                Defaults to 15000.0.
        audio_speed (float, optional): Speed factor for audio playback. Defaults to 1.0.
        autotune (bool, optional): Whether to use hyperparameter autotuning.
                                   Defaults to False.
        autotune_trials (int, optional): Number of trials for autotuning.
                                         Defaults to 50.
        autotune_n_repeats (int, optional): Number of times to repeat each trial during
                                           hyperparameter tuning. Defaults to 1.
        autotune_n_splits (int, optional): Number of splits for cross-validation during
                                          hyperparameter tuning. Defaults to 1.
        autotune_metric (Literal["val_AUPRC", "val_AUROC"], optional): Metric to
            optimize during hyperparameter tuning. Training also stops early on it and
            keeps the weights of its best epoch. Defaults to "val_AUPRC".
        device (str, optional): Where the training and test data are embedded: "CPU",
            "GPU", or "GPU:<index>" for one of several NVIDIA cards. Only BirdNET 3.0
            embeds on a GPU, and only with the GPU build of ONNX Runtime installed. A
            cache file is already embedded. Defaults to "CPU".
    Returns:
        None
    """
    from birdnet_analyzer.train.utils import train_model

    train_model(
        audio_input,
        output=output,
        test_data=test_data,
        crop_mode=crop_mode,
        overlap=overlap,
        epochs=epochs,
        batch_size=batch_size,
        val_split=val_split,
        learning_rate=learning_rate,
        use_focal_loss=use_focal_loss,
        focal_loss_gamma=focal_loss_gamma,
        focal_loss_alpha=focal_loss_alpha,
        hidden_units=hidden_units,
        dropout=dropout,
        label_smoothing=label_smoothing,
        mixup=mixup,
        upsampling_ratio=upsampling_ratio,
        upsampling_mode=upsampling_mode,
        model_formats=model_formats,
        model_save_mode=model_save_mode,
        save_cache_to=save_cache_to,
        threads=threads,
        fmin=fmin,
        fmax=fmax,
        audio_speed=audio_speed,
        autotune=autotune,
        autotune_trials=autotune_trials,
        autotune_n_repeats=autotune_n_repeats,
        autotune_n_splits=autotune_n_splits,
        autotune_metric=autotune_metric,
        birdnet=birdnet,
        device=device,
    )
