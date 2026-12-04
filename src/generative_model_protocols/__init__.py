from .auxiliary._julia import jl

jl.seval("using GenerativeModelProtocols")
jl.seval("using Optimisers")
jl.seval("using Lux")

from .auxiliary.devices import *
from .auxiliary.lux import *
from .auxiliary.optimisers import *
from .auxiliary.tabular_denoiser import *
from .diffusion_model import *
from .gaussian_mixture_model import *
from .generative_adversarial_network import *
from .generative_model_protocol import *
from .normalizing_flow import *
from .statistical_distances.distance_metrics import *
from .statistical_distances.statistical_distances import *
from .variational_autoencoder import *


def load_differential_equations_extension():
    """
    Loads the `DifferentialEquations.jl` package in Julia.
    """

    jl.seval("using DifferentialEquations")


def load_distribution_distance_extension():
    """
    Loads the distribution distance extension packages in Julia, including
    `Tulip.jl`, `Distances.jl`, and `OptimalTransport.jl`.
    """
    jl.seval("using Tulip")
    jl.seval("using Distances")
    jl.seval("using OptimalTransport")


def load_save_load_extension():
    """
    Loads the save and load extension packages in Julia, including `FileIO.jl`
    and `HDF5.jl`.
    """
    jl.seval("using FileIO")
    jl.seval("using HDF5")


__all__ = [
    "ActivationFunction",
    "Chain",
    "Dense",
    "Device",
    "DiffusionModel",
    "DistanceMetric",
    "GaussianMixtureModel",
    "GenerativeAdversarialNetwork",
    "GenerativeModelProtocol",
    "NormalizingFlow",
    "TabularDenoiser",
    "TrainingDataNormalization",
    "VariationalAutoencoder",
    "default_diffusion_model",
    "default_gaussian_mixture_model",
    "default_generative_adversarial_network",
    "default_normalizing_flow",
    "default_tabular_denoiser",
    "default_variational_autoencoder",
    "earth_movers_distance",
    "energy_distance",
    "load_differential_equations_extension",
    "load_distribution_distance_extension",
    "load_save_load_extension",
    "sinkhorn_distance",
]
