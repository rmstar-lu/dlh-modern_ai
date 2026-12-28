#!/usr/bin/env python3
"""
A function that loads a pretrained CNN model (e.g., MobileNetV2) from
Keras applications, removes its classification head, and freezes its weights.

The function should:

Load MobileNetV2 with weights="imagenet", input_shape=(224, 224, 3)
and without it's classification head
Freeze the base model
Add a GlobalAveragePooling2D layer on top

Return a Keras Model that outputs features from input images using the
frozen base model.
"""
from tensorflow import keras


def build_feature_extractor():
    """
    Build a model that outputs features from input images using the
    frozen base model of MobileNetV2
    """
    base_model = keras.applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
    )
    base_model.trainable = False

    X = inputs = keras.Input((224, 224, 3))
    # This scales pixels to [-1, 1]:
    # X = keras.applications.mobilenet_v2.preprocess_input(X)
    Y = base_model(X, training=False)
    outputs = keras.layers.GlobalAveragePooling2D()(Y)
    model = keras.Model(inputs, outputs)
    return model
