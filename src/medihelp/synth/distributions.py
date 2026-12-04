"""Reusable probability distributions used by the synthetic engines (all driven by a numpy Generator)."""
from __future__ import annotations

import math

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def categorical(rng: np.random.Generator, labels, probs):
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum()
    return labels[rng.choice(len(labels), p=probs)]


def softmax_choice(rng: np.random.Generator, labels, logits):
    logits = np.asarray(logits, dtype=float)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    idx = rng.choice(len(labels), p=p)
    return labels[idx], p


def truncated_normal(rng: np.random.Generator, mean, sd, low, high, size=None):
    """Rejection-free truncated normal via clipping of a resampled draw (vectorised, bounded loops)."""
    x = rng.normal(mean, sd, size)
    if size is None:
        for _ in range(8):
            if low <= x <= high:
                return float(x)
            x = rng.normal(mean, sd)
        return float(min(max(x, low), high))
    x = np.asarray(x, dtype=float)
    bad = (x < low) | (x > high)
    for _ in range(8):
        if not bad.any():
            break
        x[bad] = rng.normal(mean if np.isscalar(mean) else np.asarray(mean)[bad],
                            sd if np.isscalar(sd) else np.asarray(sd)[bad])
        bad = (x < low) | (x > high)
    return np.clip(x, low, high)


def lognormal_median(rng: np.random.Generator, median, sigma, size=None):
    return rng.lognormal(np.log(median), sigma, size)


def poisson(rng: np.random.Generator, lam, size=None):
    return rng.poisson(lam, size)


def negbin_mean(rng: np.random.Generator, mean, k, size=None):
    """Negative binomial parametrised by mean and dispersion k (var = mean + mean^2/k)."""
    mean = np.maximum(np.asarray(mean, dtype=float), 1e-9)
    p = k / (k + mean)
    return rng.negative_binomial(k, p, size)


def weibull_time(rng: np.random.Generator, shape, scale, size=None):
    """Survival-time draw T ~ Weibull(shape, scale)."""
    return scale * rng.weibull(shape, size)


def weibull_truncated(rng: np.random.Generator, shape, scale, upper):
    """Weibull draw conditioned on T <= upper (inverse-CDF method)."""
    u = rng.uniform()
    F_upper = 1 - math.exp(-((upper / scale) ** shape))
    return scale * (-math.log(1 - u * F_upper)) ** (1 / shape)


def mixture_lognormal(rng: np.random.Generator, median, sigma, long_prob, long_factor):
    """Two-component lognormal mixture: routine stays + long-stay tail."""
    if rng.uniform() < long_prob:
        return float(rng.lognormal(np.log(median * long_factor), sigma * 0.9)), True
    return float(rng.lognormal(np.log(median), sigma)), False


def beta_scaled(rng: np.random.Generator, a, b):
    return float(rng.beta(a, b))
