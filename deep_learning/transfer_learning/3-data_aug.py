#!/usr/bin/env python3
"""
A function that creates a Keras Sequential model containing common
image data augmentation operations. This augmentation will be applied
to training images before they are passed into the pretrained CNN.

Returns: the Keras model
"""
from tensorflow import keras


def build_data_augmentation():
    """ Create a data augmentation model """
    model = keras.Sequential()
    model.add(keras.layers.RandomFlip(
        "horizontal",
        seed=42,
    ))
    model.add(keras.layers.RandomRotation(
        0.15,
        seed=42,
    ))
    model.add(keras.layers.RandomZoom(
        0.15,
        seed=42,
    ))
    model.add(keras.layers.RandomContrast(
        0.1,
        value_range=(-1., 1.),
        seed=42,
    ))

    return model
