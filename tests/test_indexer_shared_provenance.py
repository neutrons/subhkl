"""The indexer resolves shared-storage inputs and carries the stack's provenance.

Like ``solve`` and ``integrator``, the ``indexer`` command passes its HDF5
inputs through ``_resolve_cli_input`` (so a Galaxy JSON pointer given as
``--nexus`` reaches the indexer as the merged stack it points to, and is
recorded as the output's ``source``) and copies the stack's raw-file
provenance (``source_files``, ``files``, ``file_offsets``) into its output.
"""

from unittest.mock import patch

import h5py
import numpy as np

from subhkl.io import parser
from subhkl.io.shared_storage import (
    allocate_shared_artifact_path,
    write_shared_pointer,
)

RAW_RUNS = [
    "/SNS/MANDI/IPTS-1/nexus/MANDI_11613.nxs.h5",
    "/SNS/MANDI/IPTS-1/nexus/MANDI_11614.nxs.h5",
]


def _fake_run_index(received):
    """Stand in for the optimizer: write what run_index writes about its inputs."""

    def run(**kwargs):
        received.update(kwargs)
        with h5py.File(kwargs["output_peaks_filename"], "w") as f:
            f.attrs["source"] = kwargs["original_nexus_filename"]
            f["peaks/h"] = np.array([1])

    return run


def _write_stack(path):
    with h5py.File(path, "w") as f:
        f.attrs["instrument"] = "MANDI"
        f["images"] = np.zeros((4, 2, 2), dtype=np.float32)
        f["bank_ids"] = np.array([1, 2, 1, 2], dtype=np.int32)
        f["file_offsets"] = np.array([0, 2])
        f["files"] = np.array([b"MANDI_11613.nxs.h5", b"MANDI_11614.nxs.h5"])
        f.create_dataset(
            "source_files", data=RAW_RUNS, dtype=h5py.string_dtype("utf-8")
        )


def _run_indexer(peaks, out, nexus):
    received = {}
    with patch.object(parser, "run_index", _fake_run_index(received)):
        parser.indexer(
            peaks_h5_filename=str(peaks),
            output_peaks_filename=str(out),
            original_nexus_filename=str(nexus),
            instrument_name="MANDI",
            space_group="F d d 2",
        )
    return received


def _decode(values):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def test_indexer_resolves_a_shared_pointer_nexus_and_copies_provenance(
    tmp_path, monkeypatch
):
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.setenv("SUBHKL_SHARED_DIR", str(shared))

    stack, _ = allocate_shared_artifact_path("merged.h5", tag="MANDI_11613_11614")
    _write_stack(stack)
    pointer = tmp_path / "scan_ref.json"
    write_shared_pointer(pointer, stack, artifact="merged.h5")

    peaks = tmp_path / "finder.h5"
    with h5py.File(peaks, "w") as f:
        f["peaks/run_index"] = np.array([0, 1])
    out = tmp_path / "indexer.h5"

    received = _run_indexer(peaks, out, pointer)

    # The optimizer sees the stack, not the JSON pointer.
    assert received["original_nexus_filename"] == str(stack)
    assert received["peaks_h5_filename"] == str(peaks)

    with h5py.File(out, "r") as f:
        assert f.attrs["source"] == str(stack)
        assert _decode(f["source_files"][()]) == RAW_RUNS
        assert _decode(f["files"][()]) == ["MANDI_11613.nxs.h5", "MANDI_11614.nxs.h5"]
        assert f["file_offsets"][()].tolist() == [0, 2]


def test_indexer_with_a_plain_stack_path_keeps_it_and_copies_provenance(tmp_path):
    stack = tmp_path / "mesolite2.im.h5"
    _write_stack(stack)
    peaks = tmp_path / "finder.h5"
    with h5py.File(peaks, "w") as f:
        f["peaks/run_index"] = np.array([0, 1])
    out = tmp_path / "indexer.h5"

    received = _run_indexer(peaks, out, stack)

    assert received["original_nexus_filename"] == str(stack)
    with h5py.File(out, "r") as f:
        assert _decode(f["source_files"][()]) == RAW_RUNS
        assert f["file_offsets"][()].tolist() == [0, 2]
