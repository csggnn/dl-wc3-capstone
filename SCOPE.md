# Scope

This is a learning project focusing on model development and Vision AI tools.

Tools:
- PyTorch and torchvision: models, training, image transforms.
- timm: pretrained backbones.
- Hydra: configuration.
- MLflow: experiment tracking.
- ONNX and ONNX Runtime: model export and inference.
- CVAT: bounding box labeling, exported as COCO.

## Goal

The end goal is a tool which takes a WC3 1v1 screenshot and decides which of the two players is likely to win a fight, supporting the player in the decision of engaging or fleeing.

## Steps

I will approach this project in steps (not necessarily in this order):

- Find a way to ease unit labeling. A zero-shot generic unit detector (Grounding DINO) did not separate units from scenery on a test screenshot, see [experiments](experiments/README.md). The next approach to try is assisted labeling.
- Develop a dedicated unit classifier.
- Develop a dedicated unit color classifier, likely as a separate head of the same classifier model.
- Develop the full detector and classifier, comparing it with the composed pipeline.
- The decision will be based, for the moment, on the computed visible army size (food count).

## Data

Classification requires unit image patches and labels (unit type and color), while detection requires images and ground truth in the form of gameplay screenshots and bounding boxes.
Screenshots with labeled bounding boxes fit both, so there can be one shared source of data and ground truth.

Data-specific challenges and considerations:
- Data in the train, val and test splits should come from separate matches for maximum separation.
- Units can be displayed with or without health bars. Health bars on is the standard, and the detector could overfit on it. This is not an issue. We tolerate images without health bars in the training set, but we will select only images with health bars for the test set.
- A given player plays a given race. Classification for units of that player color would be more effective if restricted to that race. The upper bound to the accuracy gain from exploiting this information is an intra-race classifier.
- An interesting side task, which may or may not support the end goal, would be the classification of a color's race, with or without bounding box input.
