from __future__ import annotations

import juliacall
import numpy as np

from ..auxiliary._julia import jl
from ..generative_model_protocol import GenerativeModelProtocol
from .distance_metrics import *


def energy_distance(
    protocol: GenerativeModelProtocol,
    data: np.ndarray,
    metric: DistanceMetric = DistanceMetric.EUCLIDEAN,
) -> float:
    """
    Computes the energy distance between the generative model and the given data.

    Args:
        model (`GenerativeModelProtocol`): The generative model to compare against the data.
        data (`list[list[float]]`): The data to compare against the generative model.
        distance_metric (`DistanceMetric`, optional): The distance metric to use for computation. Defaults to `DistanceMetric.EUCLIDEAN`.

    Returns:
        `float`: The computed energy distance.
    """
    return jl.GenerativeModelProtocols.energy_distance(
        protocol._jl_protocol, jl.Matrix(data), metric = _jl_distance_eval(metric)
    )


def earth_movers_distance(
    protocol: GenerativeModelProtocol,
    data: np.ndarray,
    metric: DistanceMetric = DistanceMetric.EUCLIDEAN,
    max_iter: int = 5000,
) -> float:
    """
    Computes the Earth Mover's distance between the generative model and the given data.

    Args:
        model (`GenerativeModelProtocol`): The generative model to compare against the data.
        data (`list[list[float]]`): The data to compare against the generative model.
        distance_metric (`DistanceMetric`, optional): The distance metric to use for computation. Defaults to `DistanceMetric.EUCLIDEAN`.
        max_iter (`int`, optional): The maximum number of iterations for the optimization algorithm. Defaults to 5000.

    Returns:
        `float`: The computed Earth Mover's distance, or NaN if the Julia optimizer
        reports the transport problem as infeasible.
    """
    try:
        return jl.GenerativeModelProtocols.earth_mover_distance(
            protocol._jl_protocol,
            jl.Matrix(data),
            metric = _jl_distance_eval(metric),
            max_iter = max_iter,
        )
    except juliacall.JuliaError as error:
        if "INFEASIBLE" in str(error):
            return float("nan")
        raise


def sinkhorn_distance(
    protocol: GenerativeModelProtocol,
    data: np.ndarray,
    metric: DistanceMetric = DistanceMetric.EUCLIDEAN,
    epsilon: float = 0.05,
    atol: float = 0.0,
    rtol: float = 1e-6,
    check_convergence: int = 10,
    max_iter: int = 100_000,
    regularization: bool = False,
) -> float:
    """
    Computes the Sinkhorn distance between the generative model and the given data.

    Args:
        model (`GenerativeModelProtocol`): The generative model to compare against the data.
        data (`list[list[float]]`): The data to compare against the generative model.
        distance_metric (`DistanceMetric`, optional): The distance metric to use for computation. Defaults to `DistanceMetric.EUCLIDEAN`.
        epsilon (`float`, optional): The regularization parameter for Sinkhorn divergence (default is 0.05)
        atol (`float`, optional): The absolute tolerance for the Sinkhorn distance. Defaults to 0.0.
        rtol (`float`, optional): The relative tolerance for the Sinkhorn distance. Defaults to 1e-6.
        check_convergence (`int`, optional): The number of iterations to check for convergence. Defaults to 10.
        max_iter (`int`, optional): The maximum number of iterations for the Sinkhorn algorithm. Defaults to 100_000.
        regularization (`bool`, optional):  Whether to add the regularization term to the returned distance (default is False).

    Returns:
        `float`: The computed Sinkhorn distance, or NaN if the Julia optimizer
        reports the transport problem as infeasible.
    """
    try:
        return jl.GenerativeModelProtocols.sinkhorn_distance(
            protocol._jl_protocol,
            jl.Matrix(data),
            metric = _jl_distance_eval(metric),
            ε = epsilon,
            atol = atol,
            rtol = rtol,
            check_convergence = check_convergence,
            max_iter = max_iter,
            regularization = regularization,
        )
    except juliacall.JuliaError as error:
        if "INFEASIBLE" in str(error):
            return float("nan")
        raise


__all__ = ["earth_movers_distance", "energy_distance", "sinkhorn_distance"]
