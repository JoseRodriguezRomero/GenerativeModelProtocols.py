import unittest

import generative_model_protocols as gen_prot
from generative_model_protocols.statistical_distances.distance_metrics import (
    _jl_distance_eval,
)


class TestDistanceMetrics(unittest.TestCase):
    def test_all_enumerated_metrics_work(self):
        gen_prot.load_distribution_distance_extension()

        for metric in gen_prot.DistanceMetric:
            with self.subTest(metric=metric.name):
                self.assertIsNotNone(_jl_distance_eval(metric))
