import math

import pytest
import torch

from pear.sft.yarn import Yarn


def reference(factor: float, trained_positions: int, rotary_dim: int, base: float) -> tuple[torch.Tensor, float]:
    """The frequencies and the amplitude of transformers' _compute_yarn_parameters with its defaults, as it computes
    them."""

    def frequency_of(turns: float) -> float:
        return rotary_dim * math.log(trained_positions / (turns * 2 * math.pi)) / (2 * math.log(base))

    position_frequencies = base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim)
    kept, divided = 1.0 / position_frequencies, 1.0 / (factor * position_frequencies)
    low, high = max(math.floor(frequency_of(32)), 0), min(math.ceil(frequency_of(1)), rotary_dim - 1)
    ramp = torch.clamp((torch.arange(rotary_dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)

    return divided * ramp + kept * (1 - ramp), 0.1 * math.log(factor) + 1.0


@pytest.mark.parametrize(
    ("factor", "trained_positions", "rotary_dim", "base"),
    [(2.0, 262144, 64, 1e7), (4.0, 262144, 64, 1e7), (32.0, 4096, 64, 150000.0), (2.5, 32768, 128, 1e6)],
)
def test_the_frequencies_and_the_amplitude_are_the_reference_ones(factor, trained_positions, rotary_dim, base):
    yarn = Yarn(factor, trained_positions)
    frequencies = 1.0 / base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim)

    scaled = frequencies * torch.tensor(yarn.frequency_scales(rotary_dim, base))

    reference_frequencies, reference_amplitude = reference(factor, trained_positions, rotary_dim, base)
    torch.testing.assert_close(scaled, reference_frequencies, rtol=1e-6, atol=0.0)
    assert yarn.amplitude == pytest.approx(reference_amplitude)


def test_a_fast_frequency_is_kept_and_a_slow_one_divided():
    scales = Yarn(2.0, 262144).frequency_scales(64, 1e7)

    # frequency 14 turns 262144 * 1e7 ** (-28 / 64) / 2 pi = 36 times within the trained positions, frequency 22 0.6
    assert scales[:15] == [1.0] * 15
    assert scales[22:] == [0.5] * 10
    assert scales[15:22] == sorted(scales[15:22], reverse=True)
    assert all(0.5 < scale < 1.0 for scale in scales[15:22])


def test_a_factor_of_one_changes_nothing():
    yarn = Yarn(1.0, 262144)

    assert yarn.frequency_scales(64, 1e7) == [1.0] * 32
    assert yarn.amplitude == 1.0


def test_a_factor_below_one_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        Yarn(0.5, 262144)
