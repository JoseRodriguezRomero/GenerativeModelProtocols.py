<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo.svg" alt="GenerativeModelProtocols.jl logo" width="600">
  </picture>
</p>

[![CI](https://github.com/JoseRodriguezRomero/GenerativeModelProtocols.py/actions/workflows/ci.yml/badge.svg)](https://github.com/JoseRodriguezRomero/GenerativeModelProtocols.py/actions/workflows/ci.yml)
[![Documentation](https://github.com/JoseRodriguezRomero/GenerativeModelProtocols.py/actions/workflows/docs.yml/badge.svg)](https://github.com/JoseRodriguezRomero/GenerativeModelProtocols.py/actions/workflows/docs.yml)
[![codecov](https://codecov.io/gh/JoseRodriguezRomero/GenerativeModelProtocols.py/graph/badge.svg?token=3502GG15JH)](https://codecov.io/gh/JoseRodriguezRomero/GenerativeModelProtocols.py)

[![Checked with pyright](https://microsoft.github.io/pyright/img/pyright_badge.svg)](https://microsoft.github.io/pyright/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)


# GenerativeModelProtocols.py

A small Python bridge to [`GenerativeModelProtocols.jl`](https://github.com/JoseRodriguezRomero/GenerativeModelProtocols.jl)
using [`juliacall`](https://github.com/JuliaPy/PythonCall.jl). Model training,
sampling, and inference are performed by the Julia package; this module exposes
its constructors and protocol functions to Python.

This library wraps diverse architectures into a consistent 
`AbstractGenerativeModel` interface. Built on top of 
[`Lux.jl`](https://lux.csail.mit.edu/stable/), it delivers a developer-friendly 
experience with native GPU acceleration and maintainable code.

## Key Features

* **Unified Interface**: Standardized protocol for all generative architectures.
* **Lux Ecosystem**: Seamless integration with modern [`Lux.jl`](https://lux.csail.mit.edu/stable/) neural networks.
* **Hardware Accelerated**: Out-of-the-box support for execution on GPUs.
* **Model Persistence**: Built-in serialization mechanisms to save and 
resume workflows.

## Storage & Serialization

The package supports saving and loading trained model states for sharing and 
reuse. 

To keep the core package lightweight, serialization is handled via package 
extensions. Loading [`FileIO.jl`](https://github.com/juliaio/fileio.jl) and 
[`HDF5.jl`](https://github.com/JuliaIO/HDF5.jl) in your environment 
automatically enables the [HDF5](https://hdfgroup.org) storage backend.

## Supported Architectures

While the library includes built-in implementations of popular generative 
models, it is built for extensibility. You can easily integrate custom 
architectures by subtyping the `AbstractGenerativeModel` interface and 
implementing the required protocol methods.

The currently built-in generative model architectures are:

* (Hierarchical) [Variational Autoencoders](https://arxiv.org/abs/1312.6114)
* [Gaussian Mixture Models](https://link.springer.com/rwe/10.1007/978-0-387-73003-5_196)
* [Diffusion Models](https://arxiv.org/abs/1503.03585)
* [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661)
* [Normalizing Flows](https://arxiv.org/abs/1505.05770)

