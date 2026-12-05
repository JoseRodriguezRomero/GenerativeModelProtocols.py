from __future__ import annotations

from enum import Enum

from ..auxiliary._julia import jl


class DistanceMetric(Enum):
    """
    Enum for different supported distance metrics.

    Attributes:
        EUCLIDEAN: `sqrt(sum((x - y) .^ 2))`
        SQEUCLIDEAN: `sum((x - y) .^ 2)`
        CITYBLOCK: `sum(abs(x - y))`
        CHEBYSHEV: `max(abs(x - y))`
        MINKOWSKI: `(sum(abs(x - y) .^ p)) ^ (1/p)`
        JACCARD: `1 - sum(min(x, y)) / sum(max(x, y))`
        BRAYCURTIS: `sum(abs(x - y)) / sum(abs(x + y))`
        COSINEDIST: `1 - dot(x, y) / (norm(x) * norm(y))`
        CORRDIST: `cosine_dist(x - mean(x), y - mean(y))`
        CHISQDIST: `sum((x - y).^2 / (x + y))`
        SPANNORMDIST: `max(x - y) - min(x - y)`
        BHATTACHARYYADIST: `-log(sum(sqrt(x .* y) / sqrt(sum(x) * sum(y)))`
        HELLINGERDIST: `sqrt(1 - sum(sqrt(x .* y) / sqrt(sum(x) * sum(y))))`
        MEANABSDEVIATION: `mean(abs.(x - y))`
        MEANSQDEVIATION: `mean(abs2.(x - y))`
        RMSDEVIATION: `sqrt(msd(x, y))`
        NORMRMSDEVIATION: `rmsd(x, y) / (maximum(x) - minimum(x))`
    """

    EUCLIDEAN = 0
    SQEUCLIDEAN = 1
    CITYBLOCK = 2
    CHEBYSHEV = 3
    MINKOWSKI = 4
    JACCARD = 5
    BRAYCURTIS = 6
    COSINEDIST = 7
    CORRDIST = 8
    CHISQDIST = 9
    SPANNORMDIST = 10
    BHATTACHARYYADIST = 11
    HELLINGERDIST = 12
    MEANABSDEVIATION = 13
    MEANSQDEVIATION = 14
    RMSDEVIATION = 15
    NORMRMSDEVIATION = 16


def _jl_distance_eval(metric: DistanceMetric):
    if metric == DistanceMetric.EUCLIDEAN:
        return jl.Distances.Euclidean()
    elif metric == DistanceMetric.SQEUCLIDEAN:
        return jl.Distances.SqEuclidean()
    elif metric == DistanceMetric.CITYBLOCK:
        return jl.Distances.Cityblock()
    elif metric == DistanceMetric.CHEBYSHEV:
        return jl.Distances.Chebyshev()
    elif metric == DistanceMetric.MINKOWSKI:
        return jl.Distances.Minkowski(2)
    elif metric == DistanceMetric.JACCARD:
        return jl.Distances.Jaccard()
    elif metric == DistanceMetric.BRAYCURTIS:
        return jl.Distances.BrayCurtis()
    elif metric == DistanceMetric.COSINEDIST:
        return jl.Distances.CosineDist()
    elif metric == DistanceMetric.CORRDIST:
        return jl.Distances.CorrDist()
    elif metric == DistanceMetric.CHISQDIST:
        return jl.Distances.ChiSqDist()
    elif metric == DistanceMetric.SPANNORMDIST:
        return jl.Distances.SpanNormDist()
    elif metric == DistanceMetric.BHATTACHARYYADIST:
        return jl.Distances.BhattacharyyaDist()
    elif metric == DistanceMetric.HELLINGERDIST:
        return jl.Distances.HellingerDist()
    elif metric == DistanceMetric.MEANABSDEVIATION:
        return jl.Distances.MeanAbsDeviation()
    elif metric == DistanceMetric.MEANSQDEVIATION:
        return jl.Distances.MeanSqDeviation()
    elif metric == DistanceMetric.RMSDEVIATION:
        return jl.Distances.RMSDeviation()
    elif metric == DistanceMetric.NORMRMSDEVIATION:
        return jl.Distances.NormRMSDeviation()


__all__ = ["DistanceMetric", "_jl_distance_eval"]
