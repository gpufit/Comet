"""Run the Colab bead workflow with local CSVs and a stub for Drive and downloads."""

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from comet.core import drift_optimizer
from comet.tests.test_beads import _small_with_bead


def test_colab_fit_export_and_reload(tmp_path, monkeypatch, capsys):
    notebook = Path(__file__).resolve().parents[3] / "Colab_notebooks" / "COMET.ipynb"
    if not notebook.exists():
        pytest.skip("Colab notebook is only present in a source checkout")
    cells = {"".join(cell["source"]).splitlines()[0]: "".join(cell["source"])
             for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]
             if cell["cell_type"] == "code"}
    namespace = {}

    def run(block, **parameters):
        title, source = next((t, s) for t, s in cells.items() if t.startswith("# @title " + block + " "))
        # Substitute form values at their assignments, as Colab does.
        lines = source.splitlines()
        for name, value in parameters.items():
            i = next(i for i, line in enumerate(lines) if line.startswith(name + " ="))
            lines[i] = "{} = {!r}".format(name, value)
        exec(compile("\n".join(lines), title, "exec"), namespace)

    data, _ = _small_with_bead(-1, per_frame=30)
    columns = ["x [nm]", "y [nm]", "z [nm]", "frame"]
    csv = pd.DataFrame(data, columns=columns).to_csv(index=False).encode()
    colab = ModuleType("google.colab")
    colab.files = SimpleNamespace(upload=lambda: {"first.csv": csv}, download=lambda name: None)
    colab.drive = SimpleNamespace(mount=lambda path: None)
    google = ModuleType("google")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.chdir(tmp_path)

    run("2.1")
    run("3.1", max_drift_nm=100)
    run("3.2", remove_beads=True)
    bead_rows = namespace["bead_rows"].copy()
    assert bead_rows.any()
    run("3.3", segmentation_parameter=5, downsampling=0.5)
    preview = capsys.readouterr().out
    original = namespace["locs_for_comet"].copy()
    run("4.1")
    assert "{:,} pairs (exact)".format(namespace["fit_details"].n_pairs) in preview
    assert not namespace["fit_details"].auto_downsampled
    first_fit = namespace["drift"].copy()
    run("4.1")
    np.testing.assert_allclose(namespace["drift"], first_fit)
    np.testing.assert_array_equal(namespace["locs_for_comet"], original)
    for exclude in (False, True):
        run("5.3", **({"exclude_detected_bead_rows_from_csv": True} if exclude else {}))
        exported = pd.read_csv("corrected_dataset.csv")
        expected = data[:, :3] - first_fit[data[:, -1].astype(int), :3]
        if exclude:
            expected = expected[~bead_rows]
        np.testing.assert_allclose(exported[columns[:3]], expected, atol=0.00051)

    # Exercise the real retry path without exhausting the test runner's RAM.
    search = drift_optimizer.pair_indices_kdtree
    calls = []

    def retry_once(coordinates, distance):
        calls.append(len(coordinates))
        if len(calls) == 1:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty, False
        return search(coordinates, distance)

    with monkeypatch.context() as retry:
        retry.setattr(drift_optimizer, "pair_indices_kdtree", retry_once)
        capsys.readouterr()
        run("4.1")
        assert namespace["fit_details"].auto_downsampled
        assert calls[1] < calls[0]
        assert "using {:,} pairs".format(namespace["fit_details"].n_pairs) in capsys.readouterr().out

    # Both import paths must invalidate the previous fit and masks, even
    # when the replacement has the same row count and block 3.2 is skipped.
    drive_path = tmp_path / "gdrive" / "MyDrive"
    drive_path.mkdir(parents=True)
    replacement = data.copy()
    replacement[:, 0] += 500
    pd.DataFrame(replacement, columns=columns).to_csv(drive_path / "second.csv", index=False)
    for block, params in [("2.2", {"filename": "second.csv"}), ("2.1", {})]:
        run(block, **params)
        assert namespace["rendered"] is None
        assert namespace["locs_for_comet"] is None
        with pytest.raises(RuntimeError, match="4.1"):
            run("5.3")
        run("3.3", segmentation_parameter=5)
        assert len(namespace["locs_for_comet"]) == len(data)
        assert not namespace["bead_rows"].any()
        run("4.1")
        run("5.3")
        assert len(pd.read_csv("corrected_dataset.csv")) == len(data)
