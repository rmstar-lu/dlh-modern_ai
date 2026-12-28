# Transfer learning

## `0-frozen_extractor.py`

A function that loads a pretrained CNN model (e.g., MobileNetV2) from Keras applications, removes its classification head, and freezes its weights.

## `1-classification_head.py`

A function that attaches a custom classification head to a pretrained feature extractor.
