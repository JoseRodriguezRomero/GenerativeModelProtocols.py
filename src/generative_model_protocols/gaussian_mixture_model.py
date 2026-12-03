import numpy as np
from typing import Optional
from .auxiliary._julia import jl
from .auxiliary.lux import ActivationFunction, Chain
from .abstract_generative_model import AbstractGenerativeModel


class GaussianMixtureModel(AbstractGenerativeModel):
    """
    A class containing the general parameters needed to evaluate and train a 
    Gaussian Mixture Model (GMM). Once trained, it can be used a generative 
    model.

    Attributes:
        log_variance (`np.ndarray`): The log variance of the Gaussian components.
        means (`np.ndarray`): The means of the Gaussian components.
        predictor_network (`Chain`): The predictor network used by the GMM.
        weights (`np.ndarray`): The weights of the Gaussian components.
        _jl_model: The underlying Julia model instance. User should not modify this directly.
    """
    __module__ = "GenerativeModelProtocols"
    __slots__ = ("_jl_model",)

    def __init__(
        self,
        log_variance: Optional[np.ndarray] = None,
        means: Optional[np.ndarray] = None,
        predictor_network: Optional[Chain] = None,
        weights: Optional[np.ndarray] = None,
        _jl_model = None
    ):
        if _jl_model is not None:
            self._jl_model = _jl_model
        else:
            if (
                log_variance is None
                or means is None
                or predictor_network is None
                or weights is None
            ):
                raise ValueError(
                    "GaussianMixtureModel requires log_variance, means, predictor_network, and weights"
                )
            self._jl_model =  jl.GenerativeModelProtocols.GaussianMixtureModel(
                **{
                    "log_σ²": jl.Matrix(log_variance),
                    "μ": jl.Matrix(means),
                    "predictor_network": predictor_network._jl_chain,
                    "p": jl.Vector(weights),
                }
            )

    @property
    def log_variance(self) -> np.ndarray:
        return np.asarray(getattr(self._jl_model, "log_σ²"))

    @property
    def means(self) -> np.ndarray:
        return np.asarray(getattr(self._jl_model, "μ"))

    @property
    def predictor_network(self) -> Chain:
        return Chain(_jl_chain = self._jl_model.predictor_network)

    @property
    def weights(self) -> np.ndarray:
        return np.asarray(self._jl_model.p)


def default_gaussian_mixture_model(
        dimensions: int, 
        k: int,
        hidden_layers: int = 5,
        hidden_layer_size: int = 32,
        activation_function: ActivationFunction = ActivationFunction.SWISH,
    ):
    """
    Creates a default Gaussian Mixture Model (GMM) with the specified dimensions 
    and number of components.

    Args:
        dimensions (`int`): The number of dimensions of the data.
        k (`int`): The number of Gaussian components.
        hidden_layers (`int`, optional): The number of hidden layers in the predictor network. Defaults to 5.
        hidden_layer_size (`int`, optional): The size of the hidden layers in the predictor network. Defaults to 32.
        activation_function (`ActivationFunction`, optional): The activation function used by the predictor network. Defaults to `ActivationFunction.SWISH`.

    Returns:
        `GaussianMixtureModel`: The default GMM instance.
    """

    _jl_model = jl.seval(f"GenerativeModelProtocols.GaussianMixtureModel(\
        {dimensions},\
        {k},\
        hidden_layers = {hidden_layers},\
        hidden_layer_size = {hidden_layer_size},\
        activation_function = {activation_function.value}\
        )"
    )
    return GaussianMixtureModel(_jl_model = _jl_model)


__all__ = [
    "GaussianMixtureModel",
    "default_gaussian_mixture_model"
]

