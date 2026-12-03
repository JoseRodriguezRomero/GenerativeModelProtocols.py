from enum import Enum
from typing import Any, Optional
from ._julia import jl
from .capture_julia_display import capture_julia_display


class ActivationFunction(Enum):
    """
    An enumeration of activation functions available for use in neural network 
    layers.

    Attributes:
        RELU
        GELU
        TANH
        SIGMOID
        SOFTMAX
        LEAKYRELU
        ELU
        SWISH
        IDENTITY
    """

    RELU       = "relu"
    GELU       = "gelu"
    TANH       = "tanh"
    SIGMOID    = "sigmoid"
    SOFTMAX    = "softmax"
    LEAKYRELU  = "leakyrelu"
    ELU        = "elu"
    SWISH      = "swish"
    IDENTITY   = "identity"


class Dense:
    _jl_dense: Any

    """
    A dense layer in a neural network. This is a wrapper around the underlying 
    Julia `Lux.Dense` layer.

    Attributes:
        num_inputs (`int`): The number of input units.
        num_outputs (`int`): The number of output units.
        activation_function (`ActivationFunction`): The activation function applied to the output.
        _jl_dense: The underlying Julia model instance. User should not modify this directly.
    """
    __module__ = "GenerativeModelProtocols.Auxiliary"
    __slots__ = ("_jl_dense",)

    def __init__(
        self,
        num_inputs: Optional[int] = None,
        num_outputs: Optional[int] = None,
        activation_function: ActivationFunction = ActivationFunction.SWISH,
        _jl_dense = None
    ):
        if _jl_dense is not None:
            self._jl_dense = _jl_dense
        else:
            if num_inputs is None or num_outputs is None:
                raise ValueError("Dense requires num_inputs and num_outputs")
            self._jl_dense = jl.seval(
                f"Lux.Dense({num_inputs} => {num_outputs}, Lux.{activation_function.value})"
            )

    def __setattr__(self, name, value):
        if name == "_jl_dense" and hasattr(self, "_jl_dense"):
            raise AttributeError("_jl_dense is read-only")
        super().__setattr__(name, value)

    def __repr__(self):
        return capture_julia_display(self._jl_dense)
    
    def __str__(self):
        return self.__repr__()


class Chain:
    _jl_chain: Any

    """
    A chain of layers in a neural network. This is a wrapper around the 
    underlying Julia `Lux.Chain` layer.

    Attributes:
        layers (`tuple[Dense, ...]`): The layers in the chain.
        _jl_chain: The underlying Julia model instance. User should not modify this directly.
    """

    __module__ = "GenerativeModelProtocols.Auxiliary"
    __slots__ = ("_jl_chain",)

    def __init__(
            self,
            *layers: Dense, 
            _jl_chain = None
        ):
        if _jl_chain is not None:
            self._jl_chain = _jl_chain
        else:
            if not layers:
                raise ValueError("Chain requires at least one layer.")

            julia_layers = [
                layer._jl_dense if isinstance(layer, Dense) else layer._jl_chain
                for layer in layers
            ]

            self._jl_chain = jl.Lux.Chain(*julia_layers)

    def __setattr__(self, name, value):
        if name == "_jl_chain" and hasattr(self, "_jl_chain"):
            raise AttributeError("_jl_chain is read-only")
        super().__setattr__(name, value)

    def __repr__(self):
        return capture_julia_display(self._jl_chain)
        
    def __str__(self):
        return self.__repr__()


__all__ = [
    "ActivationFunction",
    "Dense",
    "Chain"
]

