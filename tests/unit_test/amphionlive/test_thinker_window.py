# SPDX-License-Identifier: Apache-2.0
"""AmphionLive window settings at the deployment boundary."""

import pytest

from sglang_omni.models.amphionlive.config import (
    AmphionLive9BPipelineConfig,
    AmphionLiveWindow,
)


def test_only_the_thinker_receives_window_settings() -> None:
    window = AmphionLiveWindow(
        sliding_window_mode="basic", window_high_tokens=4096, window_low_tokens=2048
    )
    config = AmphionLive9BPipelineConfig(model_path="model", window=window)
    thinker = config.stage_factory_kwargs("thinker")
    assert thinker["sliding_window_mode"] == "basic"
    assert thinker["window_high_tokens"] == 4096
    assert thinker["window_low_tokens"] == 2048
    assert "sliding_window_mode" not in config.stage_factory_kwargs("talker")


@pytest.mark.parametrize("low", [0, 4096, 4097])
def test_window_rejects_invalid_watermarks(low: int) -> None:
    with pytest.raises(ValueError, match="window_low_tokens"):
        AmphionLiveWindow(
            sliding_window_mode="basic", window_high_tokens=4096, window_low_tokens=low
        )
