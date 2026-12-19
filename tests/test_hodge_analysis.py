import numpy as np

from scloop.data.analysis_containers import (
    BootstrapAnalysis,
    HodgeAnalysis,
    LoopTrack,
)
from scloop.data.base_components import LoopClass


def test_analyze_track_loop_classes_iterates_track_ipairs_method():
    source = LoopClass(
        rank=0,
        birth=0.0,
        death=1.0,
        representatives=[[0, 1, 2]],
        coordinates_vertices_representatives=[
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
        ],
    )
    hodge_analysis = HodgeAnalysis()
    analysis = BootstrapAnalysis(
        selected_loop_classes=[[None]],
        loop_tracks={
            0: LoopTrack(
                source_class_idx=0,
                matches=[],
                hodge_analysis=hodge_analysis,
            )
        },
    )

    analysis._analyze_track_loop_classes(
        0, source, np.array([[0.0], [1.0], [0.0]], dtype=np.float64)
    )

    assert len(hodge_analysis.selected_loop_classes) == 1
