# Neural Networks

A personal collection of my ready-made neural networks, built with [PyTorch](https://pytorch.org/) and kept in one place so they are easy to find and reuse and reference.

## Models

| Model | File | Status |
|---|---|---|
| Linear Regression | [`Linear_Regression.py`](Linear_Regression.py) | Available |
| Binary Classifier (fully connected) | [`Binary_Classifer.py`](Binary_Classifier.py) | Available |
| Multiclass Classifier (fully connected) | [`Multi_Class_Classifier.py`](Multi_Class_Classifier.py) | Available |
| Convolutional Neural Network (TinyVGG) | [`CNN.py`](CNN.py) | Available |
| EfficientNet-B0 and B2 (transfer learning) | — | Planned |
| Vision Transformer (ViT, from scratch) | — | Planned |
| Vision Transformer (ViT-B/16, transfer learning) | — | Planned |

### Linear Regression

A single `nn.Linear` layer that learns a straight-line relationship from synthetic data (weight 0.7, bias 0.3), trained with L1 loss and SGD.

### Binary Classifier

A small fully connected network with ReLU activations that separates data into two classes, such as points arranged in two circles.

### Multiclass Classifier

A small fully connected network that assigns each input to one of several classes, trained with cross-entropy loss.

### TinyVGG

A compact convolutional neural network for image classification, built from blocks of convolution, ReLU and max pooling layers followed by a linear classifier.

### EfficientNet-B0 and B2

Models pretrained on ImageNet, with the feature extractor frozen and the classifier head replaced to fit a new set of image classes.

### Vision Transformer (from scratch)

A ViT-Base that splits an image into patches, turns them into embeddings and processes them with a Transformer encoder.

### Vision Transformer (ViT-B/16, transfer learning)

A pretrained ViT-B/16 with its output head replaced to classify a new set of images.

## Requirements

- Python 3
- PyTorch
- Matplotlib

```bash
pip install torch matplotlib
```

## Usage

Clone the repository and run any model script:

```bash
git clone https://github.com/Hoksolinvan/Neural_Networks.git
cd Neural_Networks
python Linear_Regression.py
```

Scripts use a CUDA GPU when one is available and otherwise run on the CPU.
