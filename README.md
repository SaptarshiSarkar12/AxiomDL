# AxiomDL

A C++23 deep learning framework built from scratch.

## Overview

AxiomDL is an educational deep learning framework focused on understanding the internals of modern machine learning systems.
The project aims to implement tensor computation, automatic differentiation, neural networks, and CPU/CUDA execution backends from the ground up.

## Goals

- Build a multidimensional tensor engine
- Implement reverse-mode automatic differentiation
- Develop reusable neural network components
- Implement training algorithms and optimizers
- Build custom CPU and NVIDIA CUDA kernels
- Explore memory management and performance optimization
- Understand deep learning systems at a low level

## Technology

- C++23
- CMake
- NVIDIA CUDA (planned)

## Architecture

The framework follows one central principle:

**One mathematical API, one autograd engine, multiple execution backends.**

## Development Status

Early development.

Current focus: Tensor representation, storage ownership, and CPU memory management.
