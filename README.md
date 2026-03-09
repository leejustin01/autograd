# Scalar Autograd Engine

A minimal automatic differentiation engine for scalar values built using **computational graphs** and **operator overloading**. This project demonstrates the core ideas behind machine learning frameworks like PyTorch by implementing gradient computation from scratch.

## Overview

This project implements a small autograd system capable of building computational graphs during mathematical operations and computing gradients using **reverse-mode automatic differentiation (backpropagation)**.

Each scalar value is represented as a node in a graph. Operations between values create connections in the graph, allowing gradients to be propagated backward to compute derivatives with respect to inputs.

## Features

- Computational graph construction during arithmetic operations
- Operator overloading for natural math expressions (`+`, `-`, `*`, `/`, `**`)
- Reverse-mode automatic differentiation
- Gradient tracking for each value
- Backpropagation using topological traversal of the graph

## Example

```python
x = Variable(2.0, name="x")
y = Value(3.0, name="y")

z = x * y + x**2
z.backward()

print(x.grad)
print(y.grad)
```

Acknowledgement

This project was developed as part of a university assignment for **CS 435 - Applied Deep Learning** at Oregon State University.
