from tensorflow import keras
ds = keras.utils.image_dataset_from_directory(
    "essai_bmp", color_mode="grayscale", image_size=(200, 200), batch_size=2)
next(iter(ds))   