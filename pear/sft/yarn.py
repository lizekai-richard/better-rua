"""YaRN (Peng et al., 2023), by which a model with rotary position embeddings reads sequences longer than those it
was trained on: a frequency that turns less than once within the trained length is divided by the factor the length
grows by, one that turns many times is kept, those between are blended, and the rotated queries and keys are scaled
up. The numbers are those of a Hugging Face config whose rope_type is "yarn" (transformers'
_compute_yarn_parameters with its defaults), which a model trained with them is served with.
"""

from __future__ import annotations

import math


class Yarn:
    """YaRN for a factor and the positions a model was trained on."""

    # A frequency that turns more than KEPT_TURNS times within the trained positions is kept, one that turns fewer
    # than DIVIDED_TURNS times is divided by the factor: YaRN's beta_fast and beta_slow.
    KEPT_TURNS = 32
    DIVIDED_TURNS = 1

    def __init__(self, factor: float, trained_positions: int) -> None:
        if factor < 1:
            raise ValueError(f"YaRN extends the positions a model reads: a factor of at least 1, not {factor}")
        self.factor = factor
        self.trained_positions = trained_positions

    def frequency_scales(self, rotary_dim: int, base: float) -> list[float]:
        """What each of the rotary_dim / 2 frequencies of a rotary embedding, base ** (-2 i / rotary_dim) for the
        i-th, is multiplied by."""
        first = max(math.floor(self._frequency_of(self.KEPT_TURNS, rotary_dim, base)), 0)
        last = min(math.ceil(self._frequency_of(self.DIVIDED_TURNS, rotary_dim, base)), rotary_dim - 1)
        if first == last:
            last += 0.001  # the reference's own guard
        scales = []
        for index in range(rotary_dim // 2):
            divided = min(max((index - first) / (last - first), 0.0), 1.0)
            scales.append((1.0 - divided) + divided / self.factor)

        return scales

    @property
    def amplitude(self) -> float:
        """What the cosines and sines of the rotation are multiplied by."""
        return 0.1 * math.log(self.factor) + 1.0 if self.factor > 1 else 1.0

    def _frequency_of(self, turns: float, rotary_dim: int, base: float) -> float:
        """The index, not whole, of the frequency that turns this many times within the trained positions."""
        return rotary_dim * math.log(self.trained_positions / (turns * 2 * math.pi)) / (2 * math.log(base))
