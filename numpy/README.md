# Learning NumPy

A collection of experiments and implementations exploring NumPy and its applications in numerical computing and machine learning.

## Projects

### 1. Neural Networks with NumPy

[ `numpyNN.py` ](numpyNN.py)

An implementation of a simple neural network using NumPy without classes.

**Concepts explored:**

- NumPy arrays and matrix operations.
- Random weight initialization.
- Sigmoid activation function and its derivative.
- Forward propagation.
- Loss calculation.
- Backpropagation and weight updates.
- Making predictions using trained weights.

### 2. Neural Networks with NumPy Using Classes

[ `numpyNNclass.py` ](numpyNNclass.py)

A class-based implementation of the same neural network, using Python OOP principles to organize the network's functionality.

**Concepts explored:**

- Classes and object initialization.
- Instance attributes and methods.
- Encapsulating neural network functionality.
- Forward propagation and backpropagation.
- Training and running predictions through class methods.

## Neural Network Architecture

Both implementations use a simple feedforward neural network consisting of:

| Layer        | Neurons |
| ------------ | :-----: |
| Input layer  |    3    |
| Hidden layer |    5    |
| Output layer |    1    |

The network uses the sigmoid activation function and learns through backpropagation.

## What I'm Learning

This project is helping me understand how neural networks work internally rather than relying on machine learning frameworks.

The focus is on understanding the mathematics and implementing the underlying operations using NumPy.

**Note:** These are educational experiments. The implementations are intentionally simple and are not intended for production use.
