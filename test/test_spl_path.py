# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from unittest.mock import Mock

import numpy as np
import pytest

from habitat.tasks.nav.nav import SPL, DistanceToGoal, Success


@pytest.mark.parametrize(
    "start, walked, success, expected",
    [
        (0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 1.0),
        (0.0, 1.0, 1.0, 0.0),
        (2.0, 2.0, 1.0, 1.0),
        (2.0, 4.0, 1.0, 0.5),
        (2.0, 4.0, 0.0, 0.0),
        (1e-10, 2e-10, 1.0, 0.5),
    ],
)
def test_spl_path_length(start, walked, success, expected):
    sim, task = Mock(), Mock()
    state = sim.get_agent_state.return_value
    state.position = np.zeros(3)
    distance, result = Mock(), Mock()
    distance.get_metric.return_value = start
    result.get_metric.return_value = 0.0
    task.measurements.measures = {
        DistanceToGoal.cls_uuid: distance,
        Success.cls_uuid: result,
    }
    spl = SPL(sim=sim, config=Mock())
    spl.reset_metric(episode=None, task=task)
    assert spl.get_metric() == 0.0

    result.get_metric.return_value = success
    state.position = np.array([walked, 0.0, 0.0])
    spl.update_metric(episode=None, task=task)
    assert spl.get_metric() == pytest.approx(expected)
