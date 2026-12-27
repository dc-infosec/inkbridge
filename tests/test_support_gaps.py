"""Count unsampled supervised source pixels with a known spatial neighbourhood."""

import numpy as np
import pytest


def test_gap_neighbours_cross_chunks_and_do_not_wrap():
    from comparison.gaps import measure

    old = np.zeros((69, 95), dtype=np.uint8)
    seen = np.zeros_like(old)
    seen[32, 32] = seen[0, 0] = seen[68, 70] = 1
    old[seen > 0] = 255
    extra = [(31, 31), (32, 33), (34, 34), (17, 17), (15, 15), (68, 94), (0, 94)]
    for y, x in extra:
        old[y, x] = 255
    packed = np.packbits(seen, axis=1, bitorder="little")
    stats = measure(packed, old, old, block=32)
    assert stats["sampled"] == 3 and stats["missed"] == 7
    assert stats["outside_1"] == 5
    assert stats["outside_4"] == 4
    assert stats["outside_16"] == 2
    assert stats["missed_ink"] == 7 and stats["missed_ink_outside_16"] == 2
    old[0, 0] = 0
    with pytest.raises(ValueError, match="supervision"):
        measure(packed, old, old, block=32)


def test_recover_source_hits_from_delivered_raster(tmp_path):
    from test_export import inputs

    from comparison.gaps import capture, measure
    from inkbridge.export import export

    case, field, data = inputs(shift=(0, 2.75))
    output = tmp_path / "case"
    export(output, case, field, data)
    seen = capture(output, field)
    got = measure(seen, data["supervision"], data["inklabels"])
    assert got["sampled"] == case["n"] and got["missed"] == 0
