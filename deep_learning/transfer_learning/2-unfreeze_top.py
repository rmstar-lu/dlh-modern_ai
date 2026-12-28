#!/usr/bin/env python3
"""
A function that unfreezes the last n_layers of the base model inside a
transfer learning pipeline, and leaves the rest frozen.

model: A full Keras Model with a base model as its second layer.
n_layers: Integer specifying how many of the last layers in the
base model should be unfrozen (set as trainable).

The function should:
Assume the base model is the first layer of the input model.
Unfreeze the last n_layers of the base model.
Leave earlier layers frozen.

Return None
"""
from tensorflow import keras


def unfreeze_top_layers(model, n_layers):
    """ Unfreeze the last n_layers of the base model """
    model.trainable = True

    for layer in model.layers[:-n_layers]:
        layer.trainable = False
