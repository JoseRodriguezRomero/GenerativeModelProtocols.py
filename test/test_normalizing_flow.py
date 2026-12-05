import unittest
import numpy as np
import generative_model_protocols as gen_prot

from auxiliary_tests import print_model_test_assert
from auxiliary_tests import model_train_test_cpu
from auxiliary_tests import model_train_test_reactant
from auxiliary_tests import save_load_protocol_test
from auxiliary_tests import statistical_distance_test


def default_velocity_field_test():
    return gen_prot.Chain(
        gen_prot.Dense(3, 5, gen_prot.ActivationFunction.RELU),
        gen_prot.Dense(5, 5, gen_prot.ActivationFunction.RELU),
        gen_prot.Dense(5, 2),
    )


def default_normalizing_flow_test():
    return gen_prot.NormalizingFlow(
        velocity_field = default_velocity_field_test()
    )


class TestNormalizingFlow(unittest.TestCase):
    def test_constructor(self):
        self.assertIsInstance(default_normalizing_flow_test(), gen_prot.NormalizingFlow)
        self.assertIsInstance(gen_prot.default_normalizing_flow(2), gen_prot.NormalizingFlow)

    def test_printing(self):
        print_model_test_assert(self, default_normalizing_flow_test())

    def test_getters(self):
        model = default_normalizing_flow_test()
        self.assertIsInstance(model.velocity_field, gen_prot.Chain)

        protocol = gen_prot.GenerativeModelProtocol(model = model)
        self.assertIsInstance(protocol.input_size, int)
        self.assertIsInstance(protocol.latent_size, int)
        self.assertTrue(
            all(isinstance(normalize_data, bool) for normalize_data in protocol.normalize_data)
        )
        self.assertIsInstance(protocol.training_data, np.ndarray)
        self.assertIsInstance(protocol.model, gen_prot.NormalizingFlow)

    def test_reassign(self):
        model = default_normalizing_flow_test()
        with self.assertRaises(BaseException):
            model._jl_model = 0

    def test_train(self):
        model_train_test_cpu(self, gen_prot.default_normalizing_flow(2))
        model_train_test_reactant(self, gen_prot.default_normalizing_flow(2))

    def test_data_synthetization(self):
        data_dims = 2
        latent_dims = data_dims

        gen_prot.load_differential_equations_extension()

        model = gen_prot.default_normalizing_flow(data_dims)
        protocol = gen_prot.GenerativeModelProtocol(model = model, normalize_data = False)

        x_test = np.random.randn(data_dims, 10)
        z_test = np.random.randn(latent_dims, 10)

        self.assertIsInstance(protocol(20), np.ndarray)
        self.assertTrue(x_test.shape == protocol.decode(z_test).shape)
        self.assertTrue(z_test.shape == protocol.encode(x_test).shape)

    def test_statistical_distances(self):
        model = gen_prot.default_normalizing_flow(2)
        statistical_distance_test(self, model, gen_prot.DistanceMetric.EUCLIDEAN)

    def test_save_load(self):
        model = gen_prot.default_normalizing_flow(2)
        save_load_protocol_test(self, model, "test_normalizing_flow.h5")

