"""IRL AWAC policy: a BCNetwork trained on IRL-relabeled rewards, wrapped as LearnedPolicy."""

from __future__ import annotations

from productsim.training.learned_policy import LearnedPolicy


class IRLAWACPolicy(LearnedPolicy):
    """Policy trained on IRL-relabeled rewards via AWAC.

    This is a BCNetwork (same as AWAC output), just with a distinct name
    for identification in eval-all and dashboard.
    """

    def __init__(
        self,
        model_path: str,
        hidden: int = 128,
    ) -> None:
        super().__init__(
            model_path=model_path,
            model_type="bc",
            hidden=hidden,
            label="irl_awac",
        )
