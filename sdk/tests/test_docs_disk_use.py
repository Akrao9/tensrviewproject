"""The guide's "Disk use" section: the worked-out sizes follow from the measured ones, and the settings, the
reserve and the folder route it names are the code's and the server page's own. Read as text, beside the code.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import tensorquill
from tensorquill import capture, sink

from _reader_helpers import flat

SDK = Path(__file__).resolve().parents[1]
GUIDE = (SDK / "RUN_ON_YOUR_JOB.md").read_text(encoding="utf-8")
DISK = GUIDE.split("### Disk use\n", 1)[1].split("\n## ", 1)[0]
SERVER = (SDK.parent / "server" / "README.md").read_text(encoding="utf-8")


def measured() -> dict[str, tuple[float, float]]:
    """Each row's plain and gzip size a step, in KB."""
    rows = {}
    for line in DISK.splitlines():
        found = re.match(r"\| (.+?) \| \d+ \| ([\d.]+) KB a step \| ([\d.]+) KB a step \|$", line)
        if found:
            rows[found.group(1)] = (float(found.group(2)), float(found.group(3)))
    return rows


def test_the_worked_out_sizes_follow_from_the_measured_ones():
    rows = measured()
    assert len(rows) == 3, rows
    full = [size for name, size in rows.items() if "full capture" in name]
    routers = rows["Granite, routers only"]
    gb = lambda kb: kb * 100_000 / 1e6  # noqa: E731  KB a step over 100,000 steps, in GB
    text = flat(DISK)
    low, high = min(gb(p) for p, _ in full), max(gb(p) for p, _ in full)
    low_gz, high_gz = min(gb(z) for _, z in full), max(gb(z) for _, z in full)
    assert f"100,000 steps of full capture is {low:.1f} to {high:.1f} GB a rank in the plain form" in text
    assert f"and {round(low_gz, 1):.1f} to {high_gz:.1f} GB with gzip" in text
    assert f"of router-only capture on Granite, {gb(routers[0]):.1f} GB and {gb(routers[1]):.1f} GB" in text
    assert "Worked out from those, not measured" in text
    # "about a third": routers only against full capture, both on Granite.
    assert 0.3 < routers[0] / rows["Granite 3.0 1B-A400M (MoE, 24 layers of 32 experts), full capture"][0] < 0.37


def test_the_settings_the_section_names_are_the_codes():
    text = flat(DISK)
    parameters = inspect.signature(tensorquill.init).parameters
    assert {"compress", "min_free_bytes", "capture"} <= set(parameters)
    assert sink.COMPRESS_ENV == "TENSORQUILL_COMPRESS" and "`TENSORQUILL_COMPRESS=gzip`" in text
    assert capture.DEFAULT_MIN_FREE_BYTES == 1 << 30 and "1 GiB by default" in text
    # No setting deletes records or parts: none of init's parameters is one, and the page says so.
    assert not [name for name in parameters if re.search(r"retention|retain|keep_last|max_files|cleanup", name)]
    assert "There is no cleanup or retention setting" in text


def test_the_store_made_again_rests_on_what_the_server_page_says():
    folder = flat(SERVER.split("## Following a records folder\n", 1)[1].split("\n## ", 1)[0])
    assert "The folder is never written into." in folder
    assert "Each records file is read from an offset kept in the store" in folder
    text = flat(DISK)
    assert "read from that page, not run here" in text
    assert "**Not measured:** the size of the server's Parquet copy" in text
