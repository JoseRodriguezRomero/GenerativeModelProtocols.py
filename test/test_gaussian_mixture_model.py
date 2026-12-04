import unittest
import numpy as np
import generative_model_protocols as gen_prot

from auxiliary_tests import print_model_test_assert
from auxiliary_tests import model_train_test_cpu
from auxiliary_tests import model_train_test_reactant
from auxiliary_tests import save_load_protocol_test
from auxiliary_tests import statistical_distance_test


def default_gaussian_mixture_model_test():
    return gen_prot.GaussianMixtureModel(
        log_variance = np.zeros((2, 2)),
        means = np.zeros((2, 2)),
        predictor_network = gen_prot.Chain(
            gen_prot.Dense(2, 5, gen_prot.ActivationFunction.RELU),
            gen_prot.Dense(5, 5, gen_prot.ActivationFunction.RELU),
            gen_prot.Dense(5, 2, gen_prot.ActivationFunction.RELU),
        ),
        weights=np.array([0.5, 0.5]),
    )


class TestGaussianMixtureModel(unittest.TestCase):
    def test_constructor(self):
        self.assertIsInstance(default_gaussian_mixture_model_test(), gen_prot.GaussianMixtureModel)
        self.assertIsInstance(gen_prot.default_gaussian_mixture_model(2, 2), gen_prot.GaussianMixtureModel)

    def test_printing(self):
        print_model_test_assert(self, default_gaussian_mixture_model_test())

    def test_getters(self):
        model = default_gaussian_mixture_model_test()
        self.assertIsInstance(model.log_variance, np.ndarray)
        self.assertIsInstance(model.means, np.ndarray)
        self.assertIsInstance(model.predictor_network, gen_prot.Chain)
        self.assertIsInstance(model.weights, np.ndarray)

        protocol = gen_prot.GenerativeModelProtocol(model = model)
        self.assertIsInstance(protocol.input_size, int)
        self.assertTrue(
            all(isinstance(normalize_data, bool) for normalize_data in protocol.normalize_data)
        )
        self.assertIsInstance(protocol.training_data, np.ndarray)
        self.assertIsInstance(protocol.model, gen_prot.GaussianMixtureModel)

    def test_reassign(self):
        model = default_gaussian_mixture_model_test()
        with self.assertRaises(BaseException):
            model._jl_model = 0

    def test_train(self):
        model_train_test_cpu(self, gen_prot.default_gaussian_mixture_model(2, 20))
        model_train_test_reactant(self, gen_prot.default_gaussian_mixture_model(2, 20))

    def test_data_synthetization(self):
        model = gen_prot.default_gaussian_mixture_model(2, 30)
        protocol = gen_prot.GenerativeModelProtocol(model = model, normalize_data = False)

        self.assertIsInstance(protocol(20), np.ndarray)

    def test_statistical_distances(self):
        model = gen_prot.default_gaussian_mixture_model(2, 20)
        statistical_distance_test(self, model, gen_prot.DistanceMetric.EUCLIDEAN)

    def test_save_load(self):
        model = gen_prot.default_gaussian_mixture_model(2, 20)
        save_load_protocol_test(self, model, "test_gaussian_mixture_model.h5")

