#!/usr/bin/env python3
"""
A function that attaches a custom classification head to a pretrained
feature extractor.

base_model: A Keras Model whose output is a pooled feature vector.
num_classes: An integer representing the number of output classes.

The head should:
Take the output of the base model
Add a dense layers with 128 filters and relu activation
Add a final classification layer

Return a new Keras Model ready for classification.
"""
from tensorflow import keras


def add_classification_head(base_model, num_classes):
    """ Attach classification head to base model """
    model = keras.Sequential()
    model.add(base_model)
    model.add(keras.layers.Dropout(0.2))
    model.add(keras.layers.Dense(
        128,
        activation="relu",
    ))
    model.add(keras.layers.Dense(
        num_classes,
        activation="softmax"
    ))
    return model
