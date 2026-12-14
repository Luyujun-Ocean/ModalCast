"""ModalCast: Stochastic Modal Decoder for probabilistic coral reef heat-stress warnings."""

from __future__ import annotations

from coral.heat import alert_level, dhw, hotspot, mmm, monthly_mean_climatology
from coral.metrics import Evaluator, fair_crps, forecast_dhw
from coral.models.baselines import DLinear, ITransformer, PatchTST, SOFTS, TimeMixer, TimesNet
from coral.models.ours import DiffusionDecoder, ModalDecoder, ModalHead, ModalNoise, TokenNoiseITransformer
from coral.models.review_revision import BasinNoise, DeepAR, MatchedResidual, interpolation_sd

__all__ = [
    "BasinNoise",
    "DLinear",
    "DeepAR",
    "DiffusionDecoder",
    "Evaluator",
    "ITransformer",
    "MatchedResidual",
    "ModalDecoder",
    "ModalHead",
    "ModalNoise",
    "PatchTST",
    "SOFTS",
    "TimeMixer",
    "TimesNet",
    "TokenNoiseITransformer",
    "alert_level",
    "dhw",
    "fair_crps",
    "forecast_dhw",
    "hotspot",
    "interpolation_sd",
    "mmm",
    "monthly_mean_climatology",
]
