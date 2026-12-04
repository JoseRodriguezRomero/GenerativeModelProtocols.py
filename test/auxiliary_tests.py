import os
from unittest.mock import patch

import juliacall
import numpy as np

import generative_model_protocols as gen_prot
from generative_model_protocols.statistical_distances import statistical_distances


def make_data(num_samples):
    t = (2.0 * np.pi) * np.random.rand(num_samples)
    
    x_noise = 0.05 * np.random.randn(num_samples)
    y_noise = 0.05 * np.random.randn(num_samples)
    
    x = np.cos(1.0 * t) + x_noise
    y = np.sin(2.0 * t) + y_noise
    
    return np.vstack((x, y))


def _print_model_test_assert(env, obj):
    env.assertIsNone(print(obj))
    env.assertTrue(len(str(obj)) > 0)


def print_model_test_assert(env, model):
    protocol = gen_prot.GenerativeModelProtocol(
        model = model,
        training_data = make_data(50)
    )
    _print_model_test_assert(env, model)
    _print_model_test_assert(env, protocol)


def model_train_test(env, model, device, **kwargs):
    training_data = make_data(50)
    protocol = gen_prot.GenerativeModelProtocol(
        model         = model,
        training_data = training_data
    )
    optimiser = gen_prot.default_optimiser(protocol)
    env.assertIsInstance(protocol, gen_prot.GenerativeModelProtocol)
    train_log = protocol.train(
        epochs    = 20, 
        optimiser = optimiser,
        device    = device,
        **kwargs
    )
    env.assertIsInstance(train_log, gen_prot.TrainingLog)
    env.assertTrue(
        all(
            isinstance(k, str) and isinstance(v, np.ndarray)
            for k, v in train_log.trace.items()
        )
    )
    env.assertIsInstance(train_log.elapsed, float)


def model_train_test_cpu(env, model, **kwargs):
    print("Testing model on CPU")
    model_train_test(env, model, device = gen_prot.Device.CPU, **kwargs)


def model_train_test_reactant(env, model, **kwargs):
    print("Testing model on Reactant (CPU backend)")
    model_train_test(env, model, device = gen_prot.Device.REACTANT_CPU, **kwargs)


def save_load_protocol_test(env, model, file_name):
    training_data = make_data(50)
    protocol = gen_prot.GenerativeModelProtocol(
        model         = model,
        training_data = training_data,
        normalize_data = gen_prot.TrainingDataNormalization.NO_NORMALIZATION
    )

    metadata = {"a": 1, "b": "test", "c": [1.0, 2.0]}

    gen_prot.load_save_load_extension()
    gen_prot.save(protocol, file_name, metadata = metadata)

    loaded_protocol, loaded_metadata = gen_prot.load(file_name, training_data = training_data)
    env.assertEqual(loaded_metadata, metadata)
    env.assertIsInstance(loaded_protocol, gen_prot.GenerativeModelProtocol)
    env.assertTrue(type(protocol.model) == type(loaded_protocol.model))
    env.assertTrue(np.allclose(protocol.training_data, loaded_protocol.training_data))

    loaded_protocol, loaded_metadata = gen_prot.load(file_name)
    env.assertEqual(loaded_metadata, metadata)
    env.assertIsInstance(loaded_protocol, gen_prot.GenerativeModelProtocol)
    env.assertTrue(type(protocol.model) == type(loaded_protocol.model))

    os.remove(file_name)


def statistical_distance_test(env, model, distance_metric = gen_prot.DistanceMetric.EUCLIDEAN):
    training_data = make_data(50)
    protocol = gen_prot.GenerativeModelProtocol(
        model         = model,
        training_data = training_data
    )
    data = make_data(50)

    gen_prot.load_distribution_distance_extension()

    energy_dist = gen_prot.energy_distance(protocol, data, metric = distance_metric)
    env.assertIsInstance(energy_dist, float)
    earth_movers_dist = gen_prot.earth_movers_distance(protocol, data, metric = distance_metric)
    env.assertIsInstance(earth_movers_dist, float)

    with patch.object(statistical_distances, "jl") as mock_julia:
        mock_julia.GenerativeModelProtocols.earth_mover_distance.side_effect = juliacall.JuliaError(
            "failed to compute optimal transport plan: INFEASIBLE"
        )
        mock_julia.GenerativeModelProtocols.sinkhorn_distance.side_effect = juliacall.JuliaError(
            "failed to compute optimal transport plan: INFEASIBLE"
        )
        infeasible_earth_movers_dist = gen_prot.earth_movers_distance(
            protocol, data, metric=distance_metric
        )
        infeasible_sinkhorn_dist = gen_prot.sinkhorn_distance(
            protocol, data, metric=distance_metric
        )
    env.assertTrue(np.isnan(infeasible_earth_movers_dist))
    env.assertTrue(np.isnan(infeasible_sinkhorn_dist))

    sinkhorn_dist = gen_prot.sinkhorn_distance(protocol, data, metric = distance_metric)
    env.assertIsInstance(sinkhorn_dist, float)
