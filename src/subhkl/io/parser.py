# src/subhkl/io/command_line_parser.py
import os
import re
import socket
import sys
from typing import Annotated

if any(
    cmd in sys.argv
    for cmd in ("rainbow-visualize", "reduce", "reduce-batch", "merge-images")
):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import typer

from subhkl.commands import (
    run_finder,
    run_finder_visualize,
    run_index,
    run_indexer_visualize,
    run_integrator_visualize,
    run_mask_visualize,
    run_merge_images,
    run_metrics,
    run_mtz_exporter,
    run_peak_predictor,
    run_rbf_integrator,
    run_reduce,
    run_reduce_batch,
    run_static_mask,
    run_sum_images,
)
from subhkl.utils.devices import restrict_to_first_device
from subhkl.viz.detector_assembly import DEFAULT_N_SIGMA

app = typer.Typer()

# Shared help text so every command documents the flag identically.
_DIALS_HELP = (
    "Also write the program's output as a DIALS ExperimentList (.expt) and "
    "reflection_table (.refl) pair. Requires the DIALS/dxtbx toolkit."
)
_DIALS_PREFIX_HELP = (
    "Output stem for the --dials files (default: the program's output filename "
    "with its extension replaced by .expt/.refl)."
)
_DIALS_POLY_HELP = (
    "Export a Laue PolychromaticBeam instead of the default monochromatic beam. "
    "More faithful to the physics, but standard DIALS tools (dials.show, "
    "dials.image_viewer) assume a monochromatic beam and cannot open it."
)
_DIALS_WAVELENGTH_HELP = (
    "Nominal (peak) wavelength in Angstroms for the monochromatic DIALS beam. "
    "Only sets the beam model for DIALS tooling; the true per-reflection "
    "wavelengths are always kept in the reflection table. Defaults to the data's "
    "representative wavelength."
)

# Reusable option annotations for the two extra --dials knobs, so every command
# declares them identically.
_DialsPolyOpt = Annotated[
    bool, typer.Option("--dials-polychromatic", help=_DIALS_POLY_HELP)
]
_DialsWavelengthOpt = Annotated[
    float | None, typer.Option("--dials-wavelength", help=_DIALS_WAVELENGTH_HELP)
]


def _maybe_export_dials(
    enabled: bool,
    read_path: str,
    name_base: str,
    instrument: str | None = None,
    prefix: str | None = None,
    image_source: str | None = None,
    polychromatic: bool = False,
    wavelength: float | None = None,
):
    """Emit DIALS .expt/.refl from a subhkl HDF5 output when --dials is set.

    ``image_source`` is the image stack (a reduce/merge HDF5) whose pixels back
    this output; when given, an ImageSet is attached so the .expt opens in DIALS
    image tools. ``polychromatic``/``wavelength`` select the exported beam model
    (see :func:`subhkl.io.dials_export.hdf5_to_dials`).
    """
    if not enabled:
        return
    # Importing our own module is safe without DIALS (dxtbx is imported lazily);
    # the toolkit is only pulled in inside hdf5_to_dials.
    from subhkl.io.dials_export import dials_output_paths, hdf5_to_dials

    expt_path, refl_path = dials_output_paths(name_base, prefix)
    try:
        _, refl_path = hdf5_to_dials(
            read_path,
            expt_path,
            refl_path,
            instrument=instrument,
            image_source=image_source,
            polychromatic=polychromatic,
            wavelength=wavelength,
        )
    except ImportError as exc:
        # DIALS/dxtbx is not installed. The program's native output above has
        # already been written, so warn about the --dials step only rather than
        # failing the whole command with a traceback.
        typer.echo(f"Skipping --dials export: {exc}", err=True)
        return
    print(f"Wrote DIALS ExperimentList to {expt_path}")
    if refl_path is not None:
        print(f"Wrote DIALS reflection_table to {refl_path}")


def detect_runner_hostname() -> str:
    """Detect the execution host name (including inside GPU Docker containers)."""
    for env_k in ("PULSAR_HOSTNAME", "HOST_HOSTNAME", "SLURM_NODELIST"):
        val = os.environ.get(env_k, "").strip()
        if val:
            return val.split(".")[0]
    nv_ver = "/proc/driver/nvidia/version"
    if os.path.isfile(nv_ver):
        try:
            with open(nv_ver, encoding="utf-8", errors="ignore") as f:
                head = f.readline()
            m = re.search(r"\((?:[^@()\s]+@)([A-Za-z0-9._-]+)\)", head)
            if m:
                cand = m.group(1).split(".")[0]
                if (
                    cand.lower() not in {"localhost", "build", "mockbuild"}
                    and "releng" not in cand.lower()
                ):
                    return cand
        except OSError:
            pass
    host = socket.gethostname().strip()
    return host.split(".")[0] if host else "PULSAR"


@app.callback()
def _main_callback() -> None:
    print(f"[pulsar] Runner host: {detect_runner_hostname()}", flush=True)


def _get_local_nvme_scratch_dir() -> str:
    """Return Tier 1 fast local NVMe scratch directory (SUBHKL_STAGING_DIR or TMPDIR)."""
    import tempfile

    raw = str(os.environ.get("SUBHKL_STAGING_DIR") or "").strip()
    if raw and not raw.startswith("$"):
        os.makedirs(raw, exist_ok=True)
        return os.path.abspath(raw)
    return os.path.abspath(tempfile.gettempdir())


def _resolve_cli_input(
    path: str | None, *, must_exist: bool = True
) -> tuple[str | None, dict | None]:
    """Resolve a CLI HDF5 input that may be a shared-storage JSON pointer or network path."""
    if not path:
        return path, None
    from subhkl.io.shared_storage import resolve_input_h5_path

    resolved, ptr_doc = resolve_input_h5_path(path, must_exist=must_exist)
    if ptr_doc is not None or os.path.abspath(resolved) != os.path.abspath(path):
        net_lbl = ptr_doc.get("network_path") if isinstance(ptr_doc, dict) else path
        print(
            f"[subhkl] Resolved shared input '{net_lbl}' -> '{resolved}'",
            flush=True,
        )
    return resolved, ptr_doc


def _copy_scan_provenance_to_derived_h5(
    scan_h5_path: str | None,
    derived_h5_path: str | None,
    *,
    instrument: str | None = None,
    space_group: str | None = None,
    pointer_meta: dict | None = None,
) -> None:
    """Copy raw NeXus provenance (`source_files`, `files`, `file_offsets`, wavelength) into thin derived HDF5s."""
    import contextlib

    import numpy as np

    if not derived_h5_path or not os.path.isfile(derived_h5_path):
        return
    with contextlib.suppress(OSError, KeyError, ValueError, TypeError):
        src_files: list[str] = []
        files_vals: list[str] = []
        file_offsets_arr = None
        merged_inst = ""
        merged_wl = None
        if isinstance(pointer_meta, dict) and isinstance(
            pointer_meta.get("source_files"), list
        ):
            src_files = [
                str(x).strip() for x in pointer_meta["source_files"] if str(x).strip()
            ]
        if scan_h5_path and os.path.isfile(scan_h5_path):
            with h5py.File(scan_h5_path, "r") as mf:
                if "source_files" in mf:
                    src_files = [
                        (
                            x.decode("utf-8", "ignore")
                            if isinstance(x, (bytes, np.bytes_))
                            else str(x)
                        ).strip()
                        for x in list(mf["source_files"][()])
                    ]
                if "files" in mf:
                    files_vals = [
                        (
                            x.decode("utf-8", "ignore")
                            if isinstance(x, (bytes, np.bytes_))
                            else str(x)
                        ).strip()
                        for x in list(mf["files"][()])
                    ]
                if "file_offsets" in mf:
                    file_offsets_arr = np.asarray(mf["file_offsets"][()])
                raw_mi = mf.attrs.get("instrument")
                if raw_mi is not None:
                    merged_inst = (
                        raw_mi.decode("utf-8", "ignore")
                        if isinstance(raw_mi, (bytes, np.bytes_))
                        else str(raw_mi)
                    ).strip()
                if "instrument/wavelength" in mf:
                    merged_wl = np.asarray(
                        mf["instrument/wavelength"][()], dtype=np.float64
                    )

        with h5py.File(derived_h5_path, "r+") as hf:
            dt_str = h5py.string_dtype(encoding="utf-8")
            if src_files and "source_files" not in hf:
                hf.create_dataset("source_files", data=src_files, dtype=dt_str)
            if not files_vals and src_files:
                files_vals = [os.path.basename(p) for p in src_files]
            if files_vals and "files" not in hf:
                hf.create_dataset("files", data=files_vals, dtype=dt_str)
            if file_offsets_arr is not None and "file_offsets" not in hf:
                hf.create_dataset("file_offsets", data=file_offsets_arr)
            inst_s = str(
                instrument
                or merged_inst
                or (pointer_meta or {}).get("instrument")
                or ""
            ).strip()
            if inst_s and "instrument" not in hf.attrs:
                hf.attrs["instrument"] = inst_s
            if merged_wl is not None and "instrument/wavelength" not in hf:
                if "instrument" in hf and not isinstance(hf["instrument"], h5py.Group):
                    del hf["instrument"]
                igrp = hf.require_group("instrument")
                igrp.create_dataset("wavelength", data=merged_wl)
            sg_s = str(space_group or "").strip()
            if sg_s and "sample/space_group" not in hf and "space_group" not in hf:
                sgrp = hf.require_group("sample")
                sgrp["space_group"] = np.bytes_(sg_s)


@app.command()
def solve(
    frames_filename: Annotated[
        str,
        typer.Argument(help="Still or rotation-scan HDF5 counts (images + bank_ids)"),
    ],
    output_filename: Annotated[
        str, typer.Argument(help="Joint orientation/geometry result HDF5")
    ],
    metadata: Annotated[
        str | None, typer.Option(help="Cell, instrument and setting metadata HDF5")
    ] = None,
    instrument: Annotated[
        str | None, typer.Option(help="Instrument name; defaults to metadata")
    ] = None,
    cell: Annotated[
        str | None,
        typer.Option(
            help="a,b,c,alpha,beta,gamma in Angstrom/degrees. With --refinement band "
            "and no cell here or in the frames file, the cell is determined from the images."
        ),
    ] = None,
    cell_volume: Annotated[
        float | None,
        typer.Option(
            help="Conventional cell volume in Angstrom^3, to set the scale of a cell "
            "determined from the images"
        ),
    ] = None,
    cell_length: Annotated[
        float | None,
        typer.Option(
            help="One conventional cell edge in Angstrom, to set the scale of a cell "
            "determined from the images"
        ),
    ] = None,
    space_group: Annotated[str | None, typer.Option(help="Space group symbol")] = None,
    geometry_from_h5: Annotated[
        str | None,
        typer.Option(
            "--geometry-from-h5",
            help="Solve file of the same instrument whose refined detector geometry "
            "is the starting geometry (band refinement; it carries over between crystals)",
        ),
    ] = None,
    wavelength_min: Annotated[
        float | None, typer.Option(help="Lower wavelength in Angstrom")
    ] = None,
    wavelength_max: Annotated[
        float | None, typer.Option(help="Upper wavelength in Angstrom")
    ] = None,
    d_min: Annotated[
        float, typer.Option(min=0.0001, help="Reflection resolution in Angstrom")
    ] = 3.2,
    binning: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Sum count pixels into bins (default: auto <=8 keeping >=32x32 bins/panel)",
        ),
    ] = None,
    proposal_binning: Annotated[
        int,
        typer.Option(min=1, help="Spatial binning for global orientation proposals"),
    ] = 32,
    n_candidates: Annotated[
        int,
        typer.Option(
            min=1, help="Maximum distinct proposed orientations in the sparse fit"
        ),
    ] = 4,
    penalty: Annotated[
        float,
        typer.Option(
            min=0.0,
            help="Group regularization across orientations; no spot detection threshold",
        ),
    ] = 1.2,
    sigma_px: Annotated[
        float,
        typer.Option(min=0.0001, help="Profile sigma in original detector pixels"),
    ] = 6.0,
    max_evals: Annotated[
        int, typer.Option(min=1, help="Joint refinement evaluation budget")
    ] = 1500,
    bootstrap: Annotated[
        str | None,
        typer.Option(
            help="Previous solve, or HDF5 orientations (N,3,3) in lab coordinates"
        ),
    ] = None,
    profile_file: Annotated[
        str | None,
        typer.Option(help="Measured shape prior HDF5 with profile/u and profile/f"),
    ] = None,
    background_file: Annotated[
        str | None,
        typer.Option(
            help="Positive expected-count images plus bank_ids; panel scales are fitted"
        ),
    ] = None,
    static_mask_file: Annotated[
        str | None,
        typer.Option(
            help="Instrument validity mask; all remaining count bins are retained"
        ),
    ] = None,
    fixed_geometry: Annotated[
        bool,
        typer.Option(
            help="Fit orientations/intensities while holding detector geometry fixed"
        ),
    ] = False,
    refine: Annotated[
        bool,
        typer.Option(
            "--refine/--no-refine",
            help="Jointly refine orientations and geometry after support fitting",
        ),
    ] = True,
    refinement: Annotated[
        str, typer.Option(help="Refinement objective: poisson or staged band")
    ] = "poisson",
    finder_peaks: Annotated[
        str | None,
        typer.Option(help="Optional finder observations for band comparison"),
    ] = None,
    refine_modes: Annotated[
        str | None,
        typer.Option(
            help="Band modes: cylindrical,axial_stretch,area,global_rot,global_trans,sample,cell,per_run,per_run_trans,panels"
        ),
    ] = None,
    runs: Annotated[
        str | None, typer.Option(help="Zero-based run indices for band refinement")
    ] = None,
    stable_runs: Annotated[
        str | None, typer.Option(help="Drift-free subset for initial band geometry")
    ] = None,
    band_zones: Annotated[
        int, typer.Option(min=60, help="Final band zone count")
    ] = 400,
    band_maxiter: Annotated[
        int, typer.Option(min=1, help="Iteration limit per band/pixel stage")
    ] = 600,
    min_deviance: Annotated[
        float,
        typer.Option(
            min=0, help="Finder comparison selection only; never applied to counts"
        ),
    ] = 100.0,
    pixel_polish: Annotated[
        bool,
        typer.Option(
            help="Fixed-assignment robust polish after band fit; requires finder peaks"
        ),
    ] = False,
    assignment_wavelength_min: Annotated[
        float | None, typer.Option(help="Prediction/pixel-polish band lower bound")
    ] = None,
    assignment_wavelength_max: Annotated[
        float | None, typer.Option(help="Prediction/pixel-polish band upper bound")
    ] = None,
    search_samples: Annotated[
        int,
        typer.Option(
            min=1,
            help="Observation budget for blind band proposals; smaller lists use all observations",
        ),
    ] = 16384,
    search_seed: Annotated[
        int, typer.Option(min=0, help="Reproducible blind band sampling seed")
    ] = 0,
    global_rot_axis: Annotated[
        str | None,
        typer.Option(
            "--global-rot-axis",
            "--detector-global-rot-axis",
            help="Axis vector for global detector rotation (e.g. '0,1,0', or 'none' for unconstrained 3D rotation)",
        ),
    ] = "0,1,0",
    border_width: Annotated[
        int,
        typer.Option(
            "--border-width",
            min=0,
            help="Detector panel border width in pixels to mask during band refinement (0 disables border masking)",
        ),
    ] = 4,
    blind_cell: Annotated[
        bool,
        typer.Option(
            "--blind-cell/--no-blind-cell",
            help="Discover unit cell blindly (3D FFT + per-run goniometer alignment on TOF events, or reciprocal-basis search on Laue/monochromatic images)",
        ),
    ] = False,
    blind_symmetry: Annotated[
        bool,
        typer.Option(
            "--blind-symmetry/--no-blind-symmetry",
            help="Leave crystal space-group symmetry undetermined: solve in the metric lattice group and stamp centred P 1 metadata for integration",
        ),
    ] = False,
    aligned_out_h5: Annotated[
        str | None,
        typer.Option(
            "--aligned-out-h5",
            help="Optional path to save per-run goniometer-aligned frames HDF5 during TOF blind cell discovery",
        ),
    ] = None,
):
    """Solve orientation support and detector geometry from counts together.

    Replaces calibrate and spherical-index. The default count path uses all
    valid bins. Band refinement can index finder observations blindly, or
    refine count data with an explicit orientation seed.
    """
    import numpy as np

    from subhkl.solve import run_solve

    try:
        frames_resolved, frames_ptr = _resolve_cli_input(frames_filename)
        assert frames_resolved is not None
        frames_filename = frames_resolved
        metadata, _ = _resolve_cli_input(metadata)
        bootstrap, _ = _resolve_cli_input(bootstrap)
        finder_peaks, _ = _resolve_cli_input(finder_peaks)
        static_mask_file, _ = _resolve_cli_input(static_mask_file)
        profile_file, _ = _resolve_cli_input(profile_file)
        background_file, _ = _resolve_cli_input(background_file)
        geometry_from_h5, _ = _resolve_cli_input(geometry_from_h5)
        sg_raw = str(space_group).strip() if space_group is not None else ""
        if sg_raw.lower() in ("auto", "blind"):
            blind_symmetry = True
            space_group = None
        elif not sg_raw:
            space_group = None
        values = [float(v.strip()) for v in cell.split(",")] if cell else None
        if refinement not in ("poisson", "band"):
            raise ValueError("refinement must be poisson or band")
        if refinement == "band":
            from subhkl.io.events import has_events
            from subhkl.scan_refine import run_scan_refinement
            from subhkl.viz.blind_workflow import (
                read_blind_metadata,
                run_blind_solve_stage,
            )

            if not refine or fixed_geometry:
                raise ValueError(
                    "band uses --refine-modes to select free geometry; omit --no-refine/--fixed-geometry"
                )
            scan_bmeta = read_blind_metadata(frames_filename) or {}
            has_sample_cell = False
            has_sample_sg = False
            scan_cell_vals: list[float] | None = None
            scan_inst: str | None = None
            with h5py.File(frames_filename, "r") as f_scan_chk:
                has_sample_cell = all(
                    f"sample/{k}" in f_scan_chk
                    for k in ("a", "b", "c", "alpha", "beta", "gamma")
                )
                if has_sample_cell:
                    scan_cell_vals = [
                        float(f_scan_chk[f"sample/{k}"][()])
                        for k in ("a", "b", "c", "alpha", "beta", "gamma")
                    ]
                has_sample_sg = (
                    "sample/space_group" in f_scan_chk or "space_group" in f_scan_chk
                )
                raw_ai = f_scan_chk.attrs.get("instrument")
                if raw_ai is not None:
                    scan_inst = (
                        raw_ai.decode("utf-8", "ignore")
                        if isinstance(raw_ai, (bytes, np.bytes_))
                        else str(raw_ai)
                    ).strip()
            eff_blind_cell = bool(
                blind_cell
                or (
                    values is None
                    and not has_sample_cell
                    and (
                        bool(scan_bmeta.get("blind_cell"))
                        or has_events(frames_filename)
                    )
                )
            )
            eff_blind_sym = bool(
                blind_symmetry
                or (
                    space_group is None
                    and not has_sample_sg
                    and bool(scan_bmeta.get("blind_symmetry"))
                )
            )
            if eff_blind_cell or eff_blind_sym:
                eff_inst = str(
                    instrument
                    or scan_inst
                    or (frames_ptr or {}).get("instrument")
                    or ""
                ).strip()
                if not eff_inst and metadata and os.path.isfile(metadata):
                    with h5py.File(metadata, "r") as f_meta:
                        raw_mi = f_meta.attrs.get("instrument")
                        if raw_mi is not None:
                            eff_inst = (
                                raw_mi.decode("utf-8", "ignore")
                                if isinstance(raw_mi, (bytes, np.bytes_))
                                else str(raw_mi)
                            ).strip()
                if not eff_inst:
                    raise ValueError(
                        "instrument is required for blind solve (pass --instrument or stamp attrs['instrument'] on frames HDF5)"
                    )
                eff_cell = values if values is not None else scan_cell_vals
                if not eff_blind_cell and eff_cell is None:
                    raise ValueError(
                        "Known-cell --blind-symmetry requires --cell or sample/a..gamma in frames HDF5; pass --blind-cell to discover the unit cell too."
                    )
                band_result = run_blind_solve_stage(
                    frames_h5=frames_filename,
                    output_h5=output_filename,
                    instrument=eff_inst,
                    wavelength_min=wavelength_min,
                    wavelength_max=wavelength_max,
                    d_min=d_min,
                    border_width=border_width,
                    refine_modes=refine_modes,
                    binning=binning,
                    blind_cell=eff_blind_cell,
                    blind_symmetry=eff_blind_sym,
                    cell=eff_cell,
                    space_group=space_group,
                    cell_volume=cell_volume,
                    cell_length=cell_length,
                    geometry_from_h5=geometry_from_h5,
                    aligned_out_h5=aligned_out_h5,
                    runs=[int(x) for x in runs.split(",")] if runs else None,
                    stable_runs=[int(x) for x in stable_runs.split(",")]
                    if stable_runs
                    else None,
                    n_zones=band_zones,
                    maxiter=band_maxiter,
                    min_deviance=min_deviance,
                    pixel_polish=pixel_polish,
                    finder=finder_peaks,
                    static_mask_file=static_mask_file,
                    search_samples=search_samples,
                    search_seed=search_seed,
                    search_candidates=n_candidates,
                    global_rot_axis=global_rot_axis,
                    assignment_wavelength=(
                        assignment_wavelength_min,
                        assignment_wavelength_max,
                    ),
                )
                if band_result["status"] != "converged":
                    raise typer.Exit(1)
                _copy_scan_provenance_to_derived_h5(
                    frames_filename,
                    output_filename,
                    instrument=eff_inst,
                    space_group=None,
                    pointer_meta=frames_ptr,
                )
                return

            band_result = run_scan_refinement(
                frames_filename,
                output_filename,
                bootstrap=bootstrap,
                finder=finder_peaks,
                instrument=instrument,
                cell=values,
                blind_cell_volume=cell_volume,
                blind_cell_length=cell_length,
                geometry_from=geometry_from_h5,
                space_group=space_group,
                wavelength=(wavelength_min, wavelength_max),
                assignment_wavelength=(
                    assignment_wavelength_min,
                    assignment_wavelength_max,
                ),
                runs=[int(x) for x in runs.split(",")] if runs else None,
                stable_runs=[int(x) for x in stable_runs.split(",")]
                if stable_runs
                else None,
                modes=[
                    m.strip()
                    for m in refine_modes.split(",")
                    if m.strip() and m.strip().lower() != "none"
                ]
                if refine_modes is not None
                else None,
                n_zones=band_zones,
                d_min=d_min,
                min_deviance=min_deviance,
                pixel_polish=pixel_polish,
                binning=binning,
                maxiter=band_maxiter,
                static_mask_file=static_mask_file,
                search_samples=search_samples,
                search_seed=search_seed,
                search_candidates=n_candidates,
                global_rot_axis=global_rot_axis,
                border_width=border_width,
            )
            if band_result["status"] != "converged":
                raise typer.Exit(1)
            _copy_scan_provenance_to_derived_h5(
                frames_filename,
                output_filename,
                instrument=instrument,
                space_group=space_group,
                pointer_meta=frames_ptr,
            )
            return
        if finder_peaks or refine_modes or runs or stable_runs or pixel_polish:
            raise ValueError("finder/mode/run/pixel options require --refinement band")
        result = run_solve(
            frames_filename,
            output_filename,
            metadata=metadata,
            instrument=instrument,
            cell=values,
            space_group=space_group,
            wavelength_min=wavelength_min,
            wavelength_max=wavelength_max,
            d_min=d_min,
            binning=8 if binning is None else binning,
            proposal_binning=proposal_binning,
            n_candidates=n_candidates,
            penalty=penalty,
            sigma_px=sigma_px,
            max_evals=max_evals,
            bootstrap=bootstrap,
            profile_file=profile_file,
            background_file=background_file,
            static_mask_file=static_mask_file,
            fixed_geometry=fixed_geometry,
            do_refine=refine,
        )
    except typer.Exit:
        raise
    except (ValueError, KeyError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    except RuntimeError as exc:
        typer.echo(f"solve failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    if result["status"] != "converged":
        raise typer.Exit(1)
    _copy_scan_provenance_to_derived_h5(
        frames_filename,
        output_filename,
        instrument=instrument,
        space_group=space_group,
        pointer_meta=frames_ptr,
    )


def apply_detector_calibration(hdf5_filename: str, instrument: str):
    """
    Reads refined detector metrology from an indexer/prediction file (if present)
    and overrides the in-memory beamlines configuration so downstream
    tasks natively use the calibrated geometry.
    """
    from subhkl.config import beamlines

    if not os.path.exists(hdf5_filename):
        return

    with h5py.File(hdf5_filename, "r") as f:
        if "detector_calibration" in f:
            print(f"Loading calibrated detector geometry from {hdf5_filename}...")
            calib_grp = f["detector_calibration"]
            count = 0
            for bank_key in calib_grp:
                bank_id = bank_key.replace("bank_", "")
                if instrument in beamlines and bank_id in beamlines[instrument]:
                    beamlines[instrument][bank_id]["center"] = calib_grp[bank_key][
                        "center"
                    ][()].tolist()
                    beamlines[instrument][bank_id]["uhat"] = calib_grp[bank_key][
                        "uhat"
                    ][()].tolist()
                    beamlines[instrument][bank_id]["vhat"] = calib_grp[bank_key][
                        "vhat"
                    ][()].tolist()
                    count += 1
            if count > 0:
                print(f"Successfully applied calibration to {count} detector panels.")


@app.command()
def finder(
    filename: Annotated[str, typer.Argument(help="Input raw/event Nexus file")],
    instrument: Annotated[str, typer.Argument(help="Instrument name")],
    output_filename: str = "output.h5",
    finder_algorithm: Annotated[
        str,
        typer.Option(
            help="Only 'sparse_rbf' remains: the peak_local_max and "
            "thresholding harvesters retired with the convex-hull stage, "
            "whose region-growing intensity they existed to seed."
        ),
    ] = "sparse_rbf",
    show_progress: bool = True,
    create_visualizations: bool = False,
    show_steps: bool = False,
    mask_file: str | None = None,
    mask_rel_erosion_radius: float | None = None,
    wavelength_min: float | None = None,
    wavelength_max: float | None = None,
    sparse_rbf_alpha: Annotated[
        float | None,
        typer.Option(
            help="Significance threshold in units of coefficient noise. Left "
            "unset it is derived so the expected number of false detections "
            "over the image is O(1), which depends on the image size; set it "
            "to demand more evidence than that."
        ),
    ] = None,
    sparse_rbf_gamma: float = 0.0,
    sparse_rbf_min_sigma: float = 1.5,
    sparse_rbf_max_sigma: Annotated[
        float | None,
        typer.Option(
            help="Bank ceiling in pixels.  The default (unset) measures it "
            "from the first batch's own bright peaks -- a truncated-moment "
            "width census with a two-aperture consistency guard -- and sets "
            "the ceiling at a high percentile of the measured widths; too "
            "few usable peaks falls back to 10 with a warning.  Set it to "
            "pin the ceiling by hand."
        ),
    ] = None,
    sparse_rbf_false_alarms_per_image: Annotated[
        float,
        typer.Option(
            help="Expected number of false peaks per image (the m0 of the "
            "false-alarm calibration). This is the parameter that sets the "
            "detection budget: the significance threshold is solved from "
            "E[false peaks] = m0 over every (position, scale) tested, so "
            "lowering it demands more evidence everywhere at once. gamma "
            "reshapes the threshold across scales at constant budget."
        ),
    ] = 0.1,
    sparse_rbf_max_fragmentation_rate: Annotated[
        float,
        typer.Option(
            help="Tolerable unsupported atoms per image -- the bank-sizing "
            "analogue of --sparse-rbf-false-alarms-per-image.  An unsupported "
            "atom is one whose leave-one-out deviance falls below the chi^2_4 "
            "95% point: the signature of one peak reported as a cluster of "
            "fragments.  Costs nothing extra: the rate maps onto the "
            "brightness quantile of the measured peak census the bank "
            "protects (peaks above it may fragment, ~2 unsupported atoms "
            "each), so it is arithmetic on window moments, not extra solves.  "
            "The realised rate is reported with the final statistics.  Set "
            "to 0 (or negative) to keep the fixed p90 census quantile."
        ),
    ] = 1.0,
    sparse_rbf_expected_peak_amplitude: Annotated[
        float | None,
        typer.Option(
            help="Brightest expected peak flux in photons, used to size the "
            "sigma bank's fragmentation control for the data.  The finder "
            "warns with a measured value to pass here when the default bank "
            "is predicted to fragment bright peaks into clusters of narrow "
            "atoms -- fragmentation sits on floating-point rounding, so an "
            "undersized bank also makes the peak set platform-dependent."
        ),
    ] = None,
    sparse_rbf_expected_background: Annotated[
        float | None,
        typer.Option(
            help="Expected background in photons/pixel, the companion of "
            "--sparse-rbf-expected-peak-amplitude (the same warning "
            "reports the measured value)."
        ),
    ] = None,
    sparse_rbf_profile_file: Annotated[
        str | None,
        typer.Option(
            help="Peak profile replacing the Gaussian atom.  'auto' (default) "
            "measures the radial profile f(u), u = r/sigma, from the first "
            "batch's own bright peaks and rebuilds the bank; a path reads a "
            "measured profile as JSON {u: [...], f: [...]}; 'gaussian' keeps "
            "the analytic Gaussian."
        ),
    ] = "auto",
    sparse_rbf_shape_ratio: Annotated[
        float,
        typer.Option(
            help="Axis ratio of elliptical shape variants added per scale, "
            "area-preserving.  The default 1.2 is the measured anisotropy of "
            "CG4D/MANDI reflections; 1.0 restores the isotropic basis (and "
            "cuts the bank convolution cost 5x)."
        ),
    ] = 1.2,
    sparse_rbf_shape_orientations: Annotated[
        int,
        typer.Option(
            help="Number of position angles for the elliptical variants "
            "(uniform over 180 deg)."
        ),
    ] = 4,
    sparse_rbf_num_sigmas: Annotated[
        int | None,
        typer.Option(
            help="Number of widths in the basis bank, spaced linearly from "
            "--sparse-rbf-min-sigma to --sparse-rbf-max-sigma. Controls the "
            "bank's resolution independently of its ceiling: raising max-sigma "
            "alone widens the spacing, which approximates a peak whose true "
            "width falls between two available scales with several atoms "
            "instead of one. The default (unset) auto-sizes an adaptive bank "
            "just dense enough to prevent exactly that fragmentation, and an "
            "explicit value below that density warns at startup."
        ),
    ] = None,
    # 64, matching MatrixFreeSparseRBFPeakFinder's own default.  This said 512
    # while the orchestrator was not forwarding it, so 512 was never what
    # actually ran -- aligning the defaults keeps "no flag given" meaning what
    # it always meant now that the flag is honored.
    sparse_rbf_chunk_size: int = 64,
    sparse_rbf_loss: Annotated[
        str,
        typer.Option(
            help="Likelihood for the peak finder. Detector frames are photon "
            "counts, so 'poisson' is the matching noise model; 'gaussian' "
            "assumes a single constant variance across the frame."
        ),
    ] = "poisson",
    max_workers: int = 16,
    dials: Annotated[bool, typer.Option("--dials", "-dials", help=_DIALS_HELP)] = False,
    dials_prefix: Annotated[
        str | None, typer.Option("--dials-prefix", help=_DIALS_PREFIX_HELP)
    ] = None,
    dials_polychromatic: _DialsPolyOpt = False,
    dials_wavelength: _DialsWavelengthOpt = None,
    multi_gpu: Annotated[
        bool,
        typer.Option(
            "--multi-gpu/--no-multi-gpu",
            help="Shard the solve across every visible GPU (the image axis "
            "of each chunk).  Off by default so one process never claims "
            "every device in the machine; scope visibility with "
            "CUDA_VISIBLE_DEVICES.",
        ),
    ] = False,
    static_mask_file: Annotated[
        str | None,
        typer.Option(
            "--static-mask-file",
            help="Static-structure mask built by `static-mask`, mapped onto "
            "the input by physical bank.  Masked pixels enter the solve as "
            "missing data (the counts are never modified) and no peak is "
            "reported from inside the mask.",
        ),
    ] = None,
):
    if not multi_gpu:
        restrict_to_first_device()
    # Pass everything straight into the core logic function
    run_finder(
        filename=filename,
        instrument=instrument,
        output_filename=output_filename,
        finder_algorithm=finder_algorithm,
        show_progress=show_progress,
        create_visualizations=create_visualizations,
        show_steps=show_steps,
        mask_file=mask_file,
        mask_rel_erosion_radius=mask_rel_erosion_radius,
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
        sparse_rbf_alpha=sparse_rbf_alpha,
        sparse_rbf_gamma=sparse_rbf_gamma,
        sparse_rbf_min_sigma=sparse_rbf_min_sigma,
        sparse_rbf_max_sigma=sparse_rbf_max_sigma,
        sparse_rbf_num_sigmas=sparse_rbf_num_sigmas,
        sparse_rbf_max_fragmentation_rate=sparse_rbf_max_fragmentation_rate,
        sparse_rbf_expected_peak_amplitude=sparse_rbf_expected_peak_amplitude,
        sparse_rbf_expected_background=sparse_rbf_expected_background,
        sparse_rbf_profile_file=sparse_rbf_profile_file,
        sparse_rbf_shape_ratio=sparse_rbf_shape_ratio,
        sparse_rbf_shape_orientations=sparse_rbf_shape_orientations,
        sparse_rbf_false_alarms_per_image=sparse_rbf_false_alarms_per_image,
        sparse_rbf_chunk_size=sparse_rbf_chunk_size,
        sparse_rbf_loss=sparse_rbf_loss,
        max_workers=max_workers,
        multi_gpu=multi_gpu,
        static_mask_file=static_mask_file,
    )
    _maybe_export_dials(
        dials,
        output_filename,
        output_filename,
        instrument,
        dials_prefix,
        image_source=filename,
        polychromatic=dials_polychromatic,
        wavelength=dials_wavelength,
    )


@app.command()
def indexer(
    peaks_h5_filename: str,
    output_peaks_filename: str,
    a: Annotated[float | None, typer.Option(help="Unit cell parameter a")] = None,
    b: Annotated[float | None, typer.Option(help="Unit cell parameter b")] = None,
    c: Annotated[float | None, typer.Option(help="Unit cell parameter c")] = None,
    alpha: Annotated[
        float | None, typer.Option(help="Unit cell parameter alpha")
    ] = None,
    beta: Annotated[float | None, typer.Option(help="Unit cell parameter beta")] = None,
    gamma: Annotated[
        float | None, typer.Option(help="Unit cell parameter gamma")
    ] = None,
    space_group: Annotated[
        str | None, typer.Option(help="Space group (e.g. 'P 1')")
    ] = None,
    wavelength_min: Annotated[float | None, typer.Option("--wavelength-min")] = None,
    wavelength_max: Annotated[float | None, typer.Option("--wavelength-max")] = None,
    ki_vec: Annotated[
        str | None,
        typer.Option(
            "--ki-vec", help="Override incident beam vector (e.g., '0,0,1' or '0,0,-1')"
        ),
    ] = None,
    original_nexus_filename: Annotated[
        str | None,
        typer.Option("--nexus", help="Original nexus file for instrument definitions"),
    ] = None,
    instrument_name: Annotated[str | None, typer.Option("--instrument")] = None,
    strategy_name: Annotated[str, typer.Option("--strategy")] = "DE",
    sigma_init: Annotated[float | None, typer.Option("--sigma-init")] = None,
    n_runs: Annotated[int, typer.Option("--n-runs", "-n")] = 1,
    population_size: Annotated[
        int, typer.Option("--population-size", "--popsize")
    ] = 1000,
    gens: Annotated[int, typer.Option("--gens")] = 100,
    seed: Annotated[int, typer.Option("--seed")] = 0,
    tolerance_deg: Annotated[float, typer.Option("--tolerance-deg")] = 0.1,
    freeze_orientation: Annotated[
        bool,
        typer.Option(
            "--freeze-orientation", help="Lock the U matrix to its initial state."
        ),
    ] = False,
    refine_lattice: Annotated[bool, typer.Option("--refine-lattice")] = False,
    lattice_bound_frac: Annotated[float, typer.Option("--lattice-bound-frac")] = 0.05,
    refine_goniometer: Annotated[bool, typer.Option("--refine-goniometer")] = False,
    refine_goniometer_axes: Annotated[
        str | None, typer.Option("--refine-goniometer-axes")
    ] = None,
    goniometer_bound_deg: Annotated[
        str,
        typer.Option(
            "--goniometer-bound-deg",
            help="Comma-separated bounds per axis or a single float",
        ),
    ] = "5.0",
    refine_goniometer_axis_vector: Annotated[
        str | None,
        typer.Option(
            "--refine-goniometer-axis-vector",
            help="Comma-separated motor names whose axis *direction* is "
            "refined (two tilt angles each about an orthonormal basis "
            "perpendicular to the nominal axis).  A goniometer mounted at "
            "a small angle to the detector frame tilts its axes -- an "
            "error the angular offsets and translations can only chase "
            "degenerately.  The refined vectors are written to "
            "goniometer/axes (nominals kept as goniometer/axes_nominal, "
            "tilt angles as goniometer/axis_tilts), so downstream stages "
            "pick them up transparently, and a calibration pass "
            "bootstraps them as its nominal geometry.",
        ),
    ] = None,
    goniometer_axis_vector_bound_deg: Annotated[
        str,
        typer.Option(
            "--goniometer-axis-vector-bound-deg",
            help="Comma-separated tilt bounds (deg) per refined axis "
            "vector, or a single float.",
        ),
    ] = "1.0",
    refine_goniometer_per_run: Annotated[
        str | None,
        typer.Option(
            "--refine-goniometer-per-run",
            help="Motor name (e.g. 'phi') to refine one bounded angle "
            "correction per scan run: per-setting positioning errors "
            "(encoder repeatability, mount settling) cannot be "
            "represented by any static geometry parameter.  Needs a "
            "merged --nexus file with file_offsets for the frame -> run "
            "bookkeeping.",
        ),
    ] = None,
    goniometer_per_run_bound_deg: Annotated[
        float,
        typer.Option(
            "--goniometer-per-run-bound-deg",
            help="Bound (deg) for each per-run angle correction.",
        ),
    ] = 0.5,
    refine_goniometer_per_run_trans: Annotated[
        bool,
        typer.Option(
            "--refine-goniometer-per-run-trans/--no-refine-goniometer-per-run-trans",
            help="Refine one bounded sample displacement (3-vector) per "
            "scan run, attached at the innermost goniometer axis: the "
            "translational twin of the per-run angle corrections (mount "
            "settling, sphere of confusion).  Needs a merged --nexus "
            "file with file_offsets.",
        ),
    ] = False,
    goniometer_per_run_trans_bound_meters: Annotated[
        float,
        typer.Option(
            "--goniometer-per-run-trans-bound-meters",
            help="Bound (meters) per component of each per-run sample displacement.",
        ),
    ] = 0.002,
    refine_goniometer_harmonics: Annotated[
        str | None,
        typer.Option(
            "--refine-goniometer-harmonics",
            help="Scan motor name (e.g. 'phi') to refine a Fourier-in-phi "
            "rocking of the crystal's effective orientation: bounded "
            "cos/sin coefficients per harmonic about fixed lab axes "
            "built from the scan axis and the beam.  Captures the "
            "phi-periodic steering that crystal-fixed anisotropic "
            "mosaicity imprints on spot positions (grows as 2 sin "
            "theta, so it dominates the high-2theta banks).",
        ),
    ] = None,
    goniometer_harmonics_orders: Annotated[
        str | None,
        typer.Option(
            "--goniometer-harmonics-orders",
            help="Comma-separated harmonic orders m (default '1,2,3,4,5,6'). "
            "Crystallographic rotation orders top out at 6, and a "
            "symmetry axis tilted from the scan axis leaks harmonic n "
            "into the n +/- 1 sidebands, so the full band is the safe "
            "default; m = 0 is always excluded (it is the motor zero "
            "the global offsets refine).  For sparse phi coverage "
            "restrict the band to keep the fit determined.",
        ),
    ] = None,
    goniometer_harmonics_axes: Annotated[
        str,
        typer.Option(
            "--goniometer-harmonics-axes",
            help="Which rocking axes get a harmonic series: 'rocking' "
            "(scan-axis x beam, the rocking-curve axis; 2M DoF), "
            "'transverse' (both axes perpendicular to the scan axis; "
            "4M), or 'full' (adds the scan axis itself for periodic "
            "drive error; 6M).",
        ),
    ] = "rocking",
    goniometer_harmonics_bound_deg: Annotated[
        float,
        typer.Option(
            "--goniometer-harmonics-bound-deg",
            help="Bound (deg) per Fourier coefficient of the rocking.",
        ),
    ] = 0.5,
    refine_goniometer_trans_axes: Annotated[
        str | None,
        typer.Option(
            "--refine-goniometer-trans-axes",
            help="Comma-separated motor names whose lever-arm translations "
            "to refine.  Defaults to the --refine-goniometer-axes list; "
            "set it separately to refine e.g. the phi-stage (sample) "
            "translation without freeing the pure-gauge phi zero point.",
        ),
    ] = None,
    refine_goniometer_trans: Annotated[
        bool, typer.Option("--refine-goniometer-trans")
    ] = False,
    goniometer_trans_bound_meters: Annotated[
        str,
        typer.Option(
            "--goniometer-trans-bound-meters",
            help="Comma-separated translation bounds per axis (meters) or a single float",
        ),
    ] = "0.005",
    refine_beam: Annotated[bool, typer.Option("--refine-beam")] = False,
    beam_bound_deg: Annotated[float, typer.Option("--beam-bound-deg")] = 1.0,
    refine_detector: Annotated[bool, typer.Option("--refine-detector")] = False,
    refine_detector_banks: Annotated[
        str | None,
        typer.Option(
            "--refine-detector-banks", help="Comma-separated bank IDs to refine"
        ),
    ] = None,
    detector_modes: Annotated[
        str,
        typer.Option(
            "--detector-modes",
            help="Comma-separated list of refinement modes (e.g. radial,global_rot,area,independent,axial_stretch)",
        ),
    ] = "independent",
    detector_trans_bound_meters: Annotated[
        float, typer.Option("--detector-trans-bound-meters")
    ] = 0.005,
    detector_rot_bound_deg: Annotated[
        float, typer.Option("--detector-rot-bound-deg")
    ] = 1.0,
    detector_global_rot_bound_deg: Annotated[
        float, typer.Option("--detector-global-rot-bound-deg")
    ] = 2.0,
    detector_global_rot_axis: Annotated[
        str | None,
        typer.Option(
            "--detector-global-rot-axis",
            help="Axis vector for global_rot_axis mode (e.g. 0,1,0)",
        ),
    ] = None,
    cylinder_axis: Annotated[
        str | None,
        typer.Option(
            "--cylinder-axis",
            help="Axis vector for global_rot_axis mode (e.g. 0,1,0)",
        ),
    ] = None,
    detector_area_bound_frac: Annotated[
        float, typer.Option("--detector-area-bound-frac")
    ] = 0.05,
    detector_global_trans_bound_meters: Annotated[
        float, typer.Option("--detector-global-trans-bound-meters")
    ] = 0.01,
    detector_radial_bound_frac: Annotated[
        float, typer.Option("--detector-radial-bound-frac")
    ] = 0.05,
    bootstrap_filename: Annotated[str | None, typer.Option("--bootstrap")] = None,
    batch_size: Annotated[int | None, typer.Option("--batch-size")] = None,
    num_candidates: Annotated[
        int | None, typer.Option(help="Number of lambda candidates (default: 64)")
    ] = None,
    index: Annotated[bool | None, typer.Option("--index/--no-index")] = None,
    dials: Annotated[bool, typer.Option("--dials", "-dials", help=_DIALS_HELP)] = False,
    dials_prefix: Annotated[
        str | None, typer.Option("--dials-prefix", help=_DIALS_PREFIX_HELP)
    ] = None,
    dials_polychromatic: _DialsPolyOpt = False,
    dials_wavelength: _DialsWavelengthOpt = None,
    radial_weight: Annotated[
        float,
        typer.Option(
            help="Dimensionless weight in [0, 1] multiplying the radial "
            "(2-theta gradient) component of the --no-index positional "
            "residual: the tangential-to-radial streak scale ratio.  1 "
            "keeps the isotropic chord, 0 fits tangential-only (measured "
            "0.27 on cg4d-t4-lysozyme)."
        ),
    ] = 1.0,
    radial_weight_poly: Annotated[
        str | None,
        typer.Option(
            help="Comma-separated polynomial coefficients for w(lambda) "
            "in Angstrom, highest degree first; overrides --radial-weight."
        ),
    ] = None,
    hkl_metric: Annotated[
        str,
        typer.Option(
            help="Basin metric for the soft indexing loss: 'isotropic' "
            "(plain fractional-hkl distance) or 'positional' (each basin "
            "warped by the Jacobian to detector displacement, radial "
            "component weighted by --radial-weight; candidate selection "
            "becomes the anisotropic assignment)."
        ),
    ] = "isotropic",
    hkl_metric_floor: Annotated[
        float,
        typer.Option(
            help="Dimensionless isotropic floor added to the positional "
            "metric; keeps the wavelength-tube null direction from "
            "becoming gauge."
        ),
    ] = 0.1,
    multi_gpu: Annotated[
        bool,
        typer.Option(
            "--multi-gpu/--no-multi-gpu",
            help="Shard the independent optimization runs across every "
            "visible GPU.  Off by default so one process never claims every "
            "device in the machine; scope visibility with "
            "CUDA_VISIBLE_DEVICES.",
        ),
    ] = False,
) -> None:
    if not multi_gpu:
        restrict_to_first_device()
    # 1. Safely Parse Comma-Separated Strings into Python Lists
    ki_vec_parsed = [float(x.strip()) for x in ki_vec.split(",")] if ki_vec else None
    gonio_axes_parsed = (
        [x.strip() for x in refine_goniometer_axes.split(",")]
        if refine_goniometer_axes
        else None
    )
    gonio_bounds_parsed = (
        [float(x.strip()) for x in goniometer_bound_deg.split(",")]
        if goniometer_bound_deg
        else [5.0]
    )
    gonio_trans_bounds_parsed = (
        [float(x.strip()) for x in goniometer_trans_bound_meters.split(",")]
        if goniometer_trans_bound_meters
        else [0.005]
    )
    gonio_axis_vec_parsed = (
        [x.strip() for x in refine_goniometer_axis_vector.split(",")]
        if refine_goniometer_axis_vector
        else None
    )
    gonio_axis_vec_bounds_parsed = (
        [float(x.strip()) for x in goniometer_axis_vector_bound_deg.split(",")]
        if goniometer_axis_vector_bound_deg
        else [1.0]
    )
    det_banks_parsed = (
        [int(x.strip()) for x in refine_detector_banks.split(",")]
        if refine_detector_banks
        else None
    )
    det_modes_parsed = (
        [x.strip().lower() for x in detector_modes.split(",")]
        if detector_modes
        else ["independent"]
    )
    global_rot_axis_parsed = (
        [float(x.strip()) for x in detector_global_rot_axis.split(",")]
        if detector_global_rot_axis
        else None
    )
    cylinder_axis = (
        [float(x.strip()) for x in cylinder_axis.split(",")] if cylinder_axis else None
    )
    # Inputs may be shared-storage pointers; the indexer records the resolved
    # --nexus stack as its source, as solve and the integrator do.
    peaks_h5_filename, _ = _resolve_cli_input(peaks_h5_filename)
    original_nexus_filename, nexus_ptr = _resolve_cli_input(original_nexus_filename)
    bootstrap_filename, _ = _resolve_cli_input(bootstrap_filename)

    # 2. Hand off to Core Logic
    run_index(
        peaks_h5_filename=peaks_h5_filename,
        output_peaks_filename=output_peaks_filename,
        a=a,
        b=b,
        c=c,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        space_group=space_group,
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
        ki_vec=ki_vec_parsed,
        original_nexus_filename=original_nexus_filename,
        instrument_name=instrument_name,
        strategy_name=strategy_name,
        sigma_init=sigma_init,
        n_runs=n_runs,
        population_size=population_size,
        gens=gens,
        seed=seed,
        tolerance_deg=tolerance_deg,
        freeze_orientation=freeze_orientation,
        refine_lattice=refine_lattice,
        lattice_bound_frac=lattice_bound_frac,
        refine_goniometer=refine_goniometer,
        refine_goniometer_axes=gonio_axes_parsed,
        goniometer_bound_deg=gonio_bounds_parsed,
        refine_goniometer_axis_vector=gonio_axis_vec_parsed,
        refine_goniometer_per_run=refine_goniometer_per_run,
        goniometer_per_run_bound_deg=goniometer_per_run_bound_deg,
        refine_goniometer_per_run_trans=refine_goniometer_per_run_trans,
        goniometer_per_run_trans_bound_meters=goniometer_per_run_trans_bound_meters,
        refine_goniometer_harmonics=refine_goniometer_harmonics,
        goniometer_harmonics_orders=(
            [int(x.strip()) for x in goniometer_harmonics_orders.split(",")]
            if goniometer_harmonics_orders
            else None
        ),
        goniometer_harmonics_axes=goniometer_harmonics_axes,
        goniometer_harmonics_bound_deg=goniometer_harmonics_bound_deg,
        refine_goniometer_trans_axes=(
            [x.strip() for x in refine_goniometer_trans_axes.split(",")]
            if refine_goniometer_trans_axes
            else None
        ),
        goniometer_axis_vector_bound_deg=gonio_axis_vec_bounds_parsed,
        refine_goniometer_trans=refine_goniometer_trans,
        goniometer_trans_bound_meters=gonio_trans_bounds_parsed,
        refine_beam=refine_beam,
        beam_bound_deg=beam_bound_deg,
        refine_detector=refine_detector,
        refine_detector_banks=det_banks_parsed,
        detector_modes=det_modes_parsed,
        detector_trans_bound_meters=detector_trans_bound_meters,
        detector_rot_bound_deg=detector_rot_bound_deg,
        detector_global_rot_bound_deg=detector_global_rot_bound_deg,
        detector_global_rot_axis=global_rot_axis_parsed,
        detector_global_trans_bound_meters=detector_global_trans_bound_meters,
        detector_radial_bound_frac=detector_radial_bound_frac,
        detector_area_bound_frac=detector_area_bound_frac,
        cylinder_axis=cylinder_axis,
        bootstrap_filename=bootstrap_filename,
        batch_size=batch_size,
        num_candidates=num_candidates,
        no_index=not index if index is not None else None,
        radial_weight=radial_weight,
        radial_weight_poly=(
            [float(x.strip()) for x in radial_weight_poly.split(",")]
            if radial_weight_poly
            else None
        ),
        hkl_metric=hkl_metric,
        hkl_metric_floor=hkl_metric_floor,
        multi_gpu=multi_gpu,
    )

    _copy_scan_provenance_to_derived_h5(
        original_nexus_filename,
        output_peaks_filename,
        instrument=instrument_name,
        space_group=space_group,
        pointer_meta=nexus_ptr,
    )

    _maybe_export_dials(
        dials,
        output_peaks_filename,
        output_peaks_filename,
        instrument_name,
        dials_prefix,
        image_source=original_nexus_filename,
        polychromatic=dials_polychromatic,
        wavelength=dials_wavelength,
    )


@app.command()
def integrator(
    filename: Annotated[str, typer.Argument(help="Merged HDF5 image stack")],
    instrument: Annotated[str, typer.Argument(help="Instrument name")],
    integration_peaks_filename: Annotated[
        str, typer.Argument(help="Predicted peaks HDF5 file")
    ],
    output_filename: Annotated[
        str, typer.Argument(help="Output integrated peaks HDF5 file")
    ],
    sigmas: Annotated[str, typer.Option(help="Unstretched peak radii")] = "1.0,2.0,4.0",
    nominal_sigma: Annotated[
        float,
        typer.Option(
            help="The typical peak radius, used as a fallback for weak reflections"
        ),
    ] = 1.0,
    anisotropic: Annotated[
        bool, typer.Option(help="Integrate anisotropic quasi-Laue peaks")
    ] = False,
    fit_mosaicity: Annotated[
        bool,
        typer.Option(
            help="Whether to fit the mosaicity separately from sample dimensions to explain peak shape. Only use in non-spherical detector geometries."
        ),
    ] = False,
    mosaicity_radial: Annotated[
        bool,
        typer.Option(
            "--mosaicity-radial/--mosaicity-isotropic",
            help="Model the mosaic spread as a streak along the per-peak "
            "2-theta gradient (a mosaic block rotated within the "
            "scattering plane stays reflective at an adjusted wavelength) "
            "instead of an isotropic 3D blur.  Requires --fit-mosaicity.",
        ),
    ] = False,
    shape_spherical: Annotated[
        bool,
        typer.Option(
            "--shape-spherical/--shape-ellipsoidal",
            help="Constrain the sample tensor to a sphere (one radius).  "
            "With --mosaicity-radial this is the hypothesis test that the "
            "spot anisotropy is streak physics rather than the parallel "
            "projection of the sample volume; a sphere is also "
            "rotation-invariant, removing any sample<->lab convention "
            "question from the shape pathway.",
        ),
    ] = False,
    mosaicity_bound_mrad: Annotated[
        float,
        typer.Option(help="Upper bound for the fitted mosaicity, in mrad."),
    ] = 10.0,
    shape_fit_min_snr: Annotated[
        float,
        typer.Option(
            help="Restrict the global shape fit to peaks whose 5x5 core "
            "exceeds this SNR over the local background.  Weak patches "
            "carry no shape information and bias the fitted widths "
            "upward (broad templates soak background pedestals).  "
            "0 keeps every peak."
        ),
    ] = 5.0,
    shape_fit_normalized: Annotated[
        bool,
        typer.Option(
            "--shape-fit-normalized/--no-shape-fit-normalized",
            help="Normalize each patch's shape-fit error by its own power "
            "so patches vote with their misfit fraction, not their "
            "brightness (a handful of bright near-beam tails otherwise "
            "dominate the global template).",
        ),
    ] = False,
    matrix_free: Annotated[
        bool,
        typer.Option(
            "--matrix-free/--no-matrix-free",
            help="Deprecated no-op: the matrix-free amplitude solve is the "
            "only integration path (one nonnegative Poisson solve per "
            "image on the finder's rate-map noise model).  The per-patch "
            "fit it replaced was retired after losing on every common "
            "reflection set; --no-matrix-free is an error.",
        ),
    ] = True,
    matrix_free_profile: Annotated[
        str,
        typer.Option(
            help="Radial atom profile for --matrix-free: 'gaussian' "
            "(analytic), 'auto' (measure the family's trunk from "
            "isolated bright peaks in Mahalanobis coordinates of the "
            "projected shape model -- the finder's low-rank census with "
            "known centroids and covariances -- falling back to the "
            "Gaussian if too few qualify), or a path to a finder-style "
            "profile JSON."
        ),
    ] = "gaussian",
    matrix_free_fp_target: Annotated[
        float | None,
        typer.Option(
            help="Expected number of FALSE admissions over the whole "
            "dataset for the matrix-free L1 gate; the admission "
            "threshold is z = Phi^-1(1 - fp_target/n_predictions) -- "
            "the finder's false-alarm calibration with the "
            "integrator's own test count.  Unset (the default) applies "
            "no gate: elimination happens only at the nonnegativity "
            "boundary.  Eliminated reflections are censored (sigI = 0, "
            "dropped from the export); the gate is a purity/"
            "completeness dial, measured -31 points of completeness at "
            "z = 2.17 on cg4d-t4-lysozyme."
        ),
    ] = None,
    static_mask_file: Annotated[
        str | None,
        typer.Option(
            help="Static-structure mask HDF5 (from `static-mask`), mapped "
            "onto the input by bank id.  With --matrix-free, masked "
            "pixels are excluded from both the rate-map background and "
            "the amplitude likelihood as missing data."
        ),
    ] = None,
    rel_border_width: Annotated[
        float, typer.Option(help="Border width in fraction of image size")
    ] = 0.03,
    allow_negative: Annotated[
        bool,
        typer.Option(
            "--allow-negative/--no-allow-negative",
            help="Take one unconstrained Fisher-scoring step around the "
            "joint nonnegative Poisson MLE so weak reflections carry "
            "unbiased signed intensities I +- sigI for downstream "
            "Bayesian/Careless merging instead of being censored at zero.",
        ),
    ] = False,
    show_progress: Annotated[bool, typer.Option("--show-progress")] = True,
    create_visualizations: bool = False,
    chunk_size: int = 256,
    max_workers: Annotated[
        int | None, typer.Option(help="Maximum number of CPU tasks for visualization.")
    ] = None,
    dials: Annotated[bool, typer.Option("--dials", "-dials", help=_DIALS_HELP)] = False,
    dials_prefix: Annotated[
        str | None, typer.Option("--dials-prefix", help=_DIALS_PREFIX_HELP)
    ] = None,
    dials_polychromatic: _DialsPolyOpt = False,
    dials_wavelength: _DialsWavelengthOpt = None,
    tof_gate: Annotated[
        str,
        typer.Option(
            help="Time-of-flight gating, used when the images file carries "
            "events (reduce --events): each reflection is integrated from "
            "the events inside a time window around its predicted time of "
            "flight, with the background taken from time sidebands on the "
            "same pixels.  'auto' measures the window from the data, "
            "'lo,hi' sets its edges relative to the predicted time (e.g. "
            "'-0.01,0.015'), 'off' integrates the whole wavelength band."
        ),
    ] = "auto",
    tof_gate_coverage: Annotated[
        float,
        typer.Option(
            help="Fraction of the stacked Bragg excess the measured gate holds."
        ),
    ] = 0.95,
    tof_gate_search: Annotated[
        float,
        typer.Option(help="Half-range of t / t_predicted - 1 searched for the gate."),
    ] = 0.05,
    tof_sideband_factor: Annotated[
        float,
        typer.Option(
            help="Length of the background sideband on each side of the "
            "gate, in units of the gate width."
        ),
    ] = 4.0,
    tof_sideband_measure: Annotated[
        str,
        typer.Option(
            help="How the sideband background is scaled to the gate. "
            "'spectrum' (default) uses each image's own time spectrum, so a "
            "spectrum that is curved or falls off at the band edges does not "
            "bias the background; 'time' assumes a rate flat in time."
        ),
    ] = "spectrum",
    tof_max_variance_inflation: Annotated[
        float,
        typer.Option(
            help="Limit on how much overlapping neighbours may inflate the "
            "variance of a reflection's intensity, relative to an isolated "
            "reflection. Beyond it the reflections cannot be told apart: "
            "only their sum is determined, and they are censored (sigI = 0, "
            "dropped from the export). 0 keeps every row."
        ),
    ] = 1000.0,
    tof_amplitude_ridge: Annotated[
        str,
        typer.Option(
            help="Regularisation of the joint fit of overlapping gated "
            "reflections. 'fixed' is a prior of 1000 photons on every "
            "reflection; 'counts' sets it to the gross counts under the "
            "reflection's own profile, which gives unresolved reflections a "
            "meaningful sigma but also shrinks weak, partly overlapped ones. "
            "Only used with --tof-fit gated."
        ),
    ] = "fixed",
    tof_fit: Annotated[
        str,
        typer.Option(
            help="How events are fitted. 'joint' (default) fits all "
            "reflections of a detector image at once in position and "
            "time, using the measured time profile, so reflections that "
            "share pixels are told apart by their arrival times. 'gated' "
            "is the earlier method: one tile per reflection, summed over "
            "the time gate, with sideband background."
        ),
    ] = "joint",
    auto_apply_blind_symmetry: Annotated[
        bool,
        typer.Option(
            "--auto-apply-blind-symmetry/--no-auto-apply-blind-symmetry",
            help="Automatically apply the top-ranked TOF blind crystal space group to the integrated HDF5 before MTZ export (for non-interactive batch pipelines).",
        ),
    ] = False,
):
    """
    Integrates predicted peaks using the Dense Sparse RBF network approach on GPU.
    Calculates intensities and rigorous I/SIGI via Fisher Information matrix SVD.
    """
    # click's context exists only on CLI invocation (silent=True returns None
    # for direct function calls, where no deprecation question arises), and it
    # is what knows which of the two registered names was typed.
    import click

    _ctx = click.get_current_context(silent=True)
    if _ctx is not None and _ctx.command.name == "rbf-integrator":
        print(
            "WARNING: 'rbf-integrator' is a deprecated alias; use 'integrator'.",
            file=sys.stderr,
        )
    if not matrix_free:
        raise typer.BadParameter(
            "the per-patch integrator was retired; --no-matrix-free has no "
            "implementation (see the matrix-free integration notes in "
            "subhkl.search.matrix_free)"
        )
    resolved_scan, scan_ptr = _resolve_cli_input(filename)
    resolved_peaks, _ = _resolve_cli_input(integration_peaks_filename)
    resolved_mask, _ = _resolve_cli_input(static_mask_file)
    assert resolved_scan is not None and resolved_peaks is not None
    run_rbf_integrator(
        filename=resolved_scan,
        instrument=instrument,
        integration_peaks_filename=resolved_peaks,
        output_filename=output_filename,
        sigmas=sigmas,
        nominal_sigma=nominal_sigma,
        anisotropic=anisotropic,
        fit_mosaicity=fit_mosaicity,
        mosaicity_radial=mosaicity_radial,
        shape_spherical=shape_spherical,
        mosaicity_bound_mrad=mosaicity_bound_mrad,
        shape_fit_min_snr=shape_fit_min_snr,
        shape_fit_normalized=shape_fit_normalized,
        matrix_free_profile=matrix_free_profile,
        matrix_free_fp_target=matrix_free_fp_target,
        static_mask_file=resolved_mask,
        rel_border_width=rel_border_width,
        allow_negative=allow_negative,
        show_progress=show_progress,
        create_visualizations=create_visualizations,
        chunk_size=chunk_size,
        max_workers=max_workers,
        tof_gate=tof_gate,
        tof_gate_coverage=tof_gate_coverage,
        tof_gate_search=tof_gate_search,
        tof_sideband_factor=tof_sideband_factor,
        tof_sideband_measure=tof_sideband_measure,
        tof_max_variance_inflation=tof_max_variance_inflation,
        tof_amplitude_ridge=tof_amplitude_ridge,
        tof_fit=tof_fit,
        auto_apply_blind_symmetry=auto_apply_blind_symmetry,
    )
    _copy_scan_provenance_to_derived_h5(
        resolved_scan,
        output_filename,
        instrument=instrument,
        pointer_meta=scan_ptr,
    )
    _maybe_export_dials(
        dials,
        output_filename,
        output_filename,
        instrument,
        dials_prefix,
        image_source=resolved_scan,
        polychromatic=dials_polychromatic,
        wavelength=dials_wavelength,
    )


# The command's historical name; same callback, flagged deprecated in --help
# and warned about at runtime (via ctx.command.name above).
app.command("rbf-integrator", deprecated=True, hidden=True)(integrator)


@app.command()
def metrics(
    file1: Annotated[
        str, typer.Argument(help="Primary file (e.g., indexer.h5 or predictor.h5)")
    ],
    file2: Annotated[
        str | None,
        typer.Option(
            "--file2",
            help="Optional secondary file to match against (e.g., finder.h5).",
        ),
    ] = None,
    instrument: Annotated[
        str | None,
        typer.Option(
            "--instrument",
            help="Instrument name (required if using file2 or predictor outputs).",
        ),
    ] = None,
    d_min: Annotated[
        float | None,
        typer.Option(
            "--d-min", help="Optional minimum d-spacing filter for metrics calculation."
        ),
    ] = None,
    per_run: Annotated[
        bool,
        typer.Option(
            "--per-run", help="Calculate and display metrics for each run/image."
        ),
    ] = False,
    per_peak: Annotated[
        bool,
        typer.Option(
            "--per-peak",
            help="Write the metrics/per_peak table (h, k, l, run (true frame "
            "index), panel, lambda, d_err, ang_err) to a separate HDF5 file "
            "for scripts/error_analysis.py (default: metrics_per_peak.h5, "
            "override with --per-peak-path). FILE1 is never modified.",
        ),
    ] = False,
    per_peak_path: Annotated[
        str | None,
        typer.Option("--per-peak-path", help="Custom path for --per-peak output."),
    ] = None,
    ki_vec: Annotated[
        str | None,
        typer.Option(
            "--ki-vec", help="Override incident beam vector (e.g., '0,0,1' or '0,0,-1')"
        ),
    ] = None,
    csv: Annotated[
        bool,
        typer.Option(
            "--csv",
            help="Write per-peak run_index/h/k/l/d_err/ang_err values to a CSV file "
            "(default: metrics.csv, override with --csv-path).",
        ),
    ] = False,
    csv_path: Annotated[
        str | None,
        typer.Option("--csv-path", help="Custom path for --csv output."),
    ] = None,
    plot: Annotated[
        bool,
        typer.Option(
            "--plot",
            help="Save d_err/ang_err distribution histograms to an image file "
            "(default: metrics.png, override with --plot-path). If --per-run is "
            "also set, an additional '<name>_per_run<ext>' image with one row of "
            "histograms per run/frame is saved.",
        ),
    ] = False,
    plot_path: Annotated[
        str | None,
        typer.Option("--plot-path", help="Custom path for --plot output."),
    ] = None,
    bins: Annotated[
        int | None,
        typer.Option(
            "--bins",
            help="Number of histogram bins for --plot (default: 50 for the "
            "overall histogram, 30 for the --per-run per-frame histogram).",
        ),
    ] = None,
    dials: Annotated[bool, typer.Option("--dials", "-dials", help=_DIALS_HELP)] = False,
    dials_prefix: Annotated[
        str | None,
        typer.Option(
            "--dials-prefix",
            help="Output stem for the --dials files (default: metrics.expt/.refl). "
            "Exports the reflections of the primary file being evaluated.",
        ),
    ] = None,
    dials_polychromatic: _DialsPolyOpt = False,
    dials_wavelength: _DialsWavelengthOpt = None,
):
    """
    CLI command to compute and display indexing quality metrics.
    Compares HKL accuracy internally (file1), or spatial matching between file1 (predicted) and file2 (observed).
    """
    ki_vec_parsed = [float(x.strip()) for x in ki_vec.split(",")] if ki_vec else None

    csv_output = csv_path if csv_path is not None else ("metrics.csv" if csv else None)
    plot_output = (
        plot_path if plot_path is not None else ("metrics.png" if plot else None)
    )
    per_peak_output = (
        per_peak_path
        if per_peak_path is not None
        else ("metrics_per_peak.h5" if per_peak else None)
    )

    resolved_f1, _ = _resolve_cli_input(file1)
    resolved_f2, _ = _resolve_cli_input(file2)
    assert resolved_f1 is not None

    run_metrics(
        file1=resolved_f1,
        file2=resolved_f2,
        instrument=instrument,
        d_min=d_min,
        per_run=per_run,
        per_peak_output=per_peak_output,
        ki_vec=ki_vec_parsed,
        csv_output=csv_output,
        plot_output=plot_output,
        plot_bins=bins,
    )
    _maybe_export_dials(
        dials,
        file1,
        dials_prefix if dials_prefix else "metrics",
        instrument,
        dials_prefix,
        polychromatic=dials_polychromatic,
        wavelength=dials_wavelength,
    )


@app.command()
def peak_predictor(
    filename: str,
    instrument: str,
    indexed_hdf5_filename: str,
    integration_peaks_filename: str,
    d_min: float = 1.0,
    create_visualizations: bool = False,
    space_group: str | None = None,
    wavel_min: float | None = None,
    wavel_max: float | None = None,
    max_workers: int = 16,
    dials: Annotated[bool, typer.Option("--dials", "-dials", help=_DIALS_HELP)] = False,
    dials_prefix: Annotated[
        str | None, typer.Option("--dials-prefix", help=_DIALS_PREFIX_HELP)
    ] = None,
    dials_polychromatic: _DialsPolyOpt = False,
    dials_wavelength: _DialsWavelengthOpt = None,
    rel_border_width: Annotated[
        float,
        typer.Option(
            "--rel-border-width",
            help="Fractional detector-panel border margin to exclude predicted peaks near edges.",
        ),
    ] = 0.0,
    static_mask_file: Annotated[
        str | None,
        typer.Option(
            "--static-mask-file",
            help="Optional static per-pixel mask HDF5 mapped by bank_ids.",
        ),
    ] = None,
    shared_pointer_out: Annotated[
        str | None,
        typer.Option(
            "--shared-pointer-out",
            help="Stage predicted HDF5 into mandatory SUBHKL_SHARED_DIR (ephemeral) and write JSON pointer here.",
        ),
    ] = None,
):
    import uuid

    from subhkl.io.shared_storage import publish_shared_artifact

    resolved_scan, scan_ptr = _resolve_cli_input(filename)
    resolved_idx, _ = _resolve_cli_input(indexed_hdf5_filename)
    resolved_mask, _ = _resolve_cli_input(static_mask_file)
    assert resolved_scan is not None and resolved_idx is not None

    if shared_pointer_out:
        local_tmp = os.path.join(
            _get_local_nvme_scratch_dir(),
            f"subhkl_pred_tmp_{uuid.uuid4().hex}.h5",
        )
        try:
            run_peak_predictor(
                resolved_scan,
                instrument,
                resolved_idx,
                local_tmp,
                d_min=d_min,
                wavel_min=wavel_min,
                wavel_max=wavel_max,
                space_group=space_group,
                max_workers=max_workers,
                create_visualizations=create_visualizations,
                rel_border_width=rel_border_width,
                static_mask_file=resolved_mask,
            )
            _shared_local, ptr_doc = publish_shared_artifact(
                local_tmp,
                shared_pointer_out,
                artifact="peak_predictor.h5",
                delete_after_use=True,
                metadata={
                    "instrument": instrument,
                    "source_files": (scan_ptr or {}).get("source_files"),
                },
            )
        finally:
            if os.path.exists(local_tmp):
                os.unlink(local_tmp)
        print(
            f"[subhkl] Staged ephemeral predictor -> {ptr_doc['network_path']} (pointer: {shared_pointer_out})",
            flush=True,
        )
        return

    run_peak_predictor(
        resolved_scan,
        instrument,
        resolved_idx,
        integration_peaks_filename,
        d_min=d_min,
        wavel_min=wavel_min,
        wavel_max=wavel_max,
        space_group=space_group,
        max_workers=max_workers,
        create_visualizations=create_visualizations,
        rel_border_width=rel_border_width,
        static_mask_file=resolved_mask,
    )
    _maybe_export_dials(
        dials,
        integration_peaks_filename,
        integration_peaks_filename,
        instrument,
        dials_prefix,
        image_source=resolved_scan,
        polychromatic=dials_polychromatic,
        wavelength=dials_wavelength,
    )


@app.command()
def mtz_exporter(
    indexed_h5_filename: str,
    output_mtz_filename: str,
    space_group: str = typer.Option(
        None, help="Optional. Loaded from indexer h5 if missing."
    ),
    predictions_file: Annotated[
        str | None,
        typer.Option(
            help="Predictor HDF5; adds SNAPD (distance from the "
            "integrated to the nearest predicted position, px) and "
            "SIGEFF (projected peak radius, px) columns -- per-peak "
            "systematics proxies a scaling model can learn from."
        ),
    ] = None,
    corrections_file: Annotated[
        str | None,
        typer.Option(
            help="Indexer HDF5 carrying goniometer/per_run; adds DPHI "
            "(deg) and DTX/DTY/DTZ (mm) columns with the peak's run's "
            "fitted goniometer corrections."
        ),
    ] = None,
    dials: Annotated[bool, typer.Option("--dials", "-dials", help=_DIALS_HELP)] = False,
    dials_prefix: Annotated[
        str | None, typer.Option("--dials-prefix", help=_DIALS_PREFIX_HELP)
    ] = None,
    dials_polychromatic: _DialsPolyOpt = False,
    dials_wavelength: _DialsWavelengthOpt = None,
):
    resolved_idx, _ = _resolve_cli_input(indexed_h5_filename)
    resolved_pred, _ = _resolve_cli_input(predictions_file)
    resolved_corr, _ = _resolve_cli_input(corrections_file)
    assert resolved_idx is not None
    run_mtz_exporter(
        resolved_idx,
        output_mtz_filename,
        space_group,
        predictions_file=resolved_pred,
        corrections_file=resolved_corr,
    )
    # The reflection information lives in the input indexed HDF5; the DIALS
    # files are named after the MTZ output.
    _maybe_export_dials(
        dials,
        indexed_h5_filename,
        output_mtz_filename,
        None,
        dials_prefix,
        polychromatic=dials_polychromatic,
        wavelength=dials_wavelength,
    )


@app.command()
def reduce(
    nexus_filename: str,
    output_filename: str,
    instrument: str,
    wavelength_min: Annotated[
        float | None, typer.Option(help="Override min wavelength")
    ] = None,
    wavelength_max: Annotated[
        float | None, typer.Option(help="Override max wavelength")
    ] = None,
    dials: Annotated[bool, typer.Option("--dials", "-dials", help=_DIALS_HELP)] = False,
    dials_prefix: Annotated[
        str | None, typer.Option("--dials-prefix", help=_DIALS_PREFIX_HELP)
    ] = None,
    dials_polychromatic: _DialsPolyOpt = False,
    dials_wavelength: _DialsWavelengthOpt = None,
    store_events: Annotated[
        bool | None,
        typer.Option(
            "--events/--no-events",
            help="Keep the event times of flight next to the images, sorted "
            "by pixel, so the integrator can gate each reflection in time. "
            "Default: on for instruments with a moderator distance (L1) in "
            "their settings.",
        ),
    ] = None,
):
    resolved_nxs, _ = _resolve_cli_input(nexus_filename)
    assert resolved_nxs is not None
    run_reduce(
        resolved_nxs,
        output_filename,
        instrument,
        wavelength_min,
        wavelength_max,
        store_events=store_events,
    )
    _maybe_export_dials(
        dials,
        output_filename,
        output_filename,
        instrument,
        dials_prefix,
        polychromatic=dials_polychromatic,
        wavelength=dials_wavelength,
    )


@app.command()
def reduce_batch(
    nexus_filenames: Annotated[
        list[str],
        typer.Argument(
            help="List of input NeXus (.nxs.h5) files to reduce in parallel"
        ),
    ],
    output_dir: Annotated[
        str,
        typer.Option("--output-dir", "-o", help="Directory for *.reduce.h5 outputs"),
    ] = "out",
    instrument: Annotated[
        str, typer.Option("--instrument", "-i", help="Instrument name")
    ] = "CG4D",
    wavelength_min: Annotated[
        float | None, typer.Option(help="Override min wavelength")
    ] = None,
    wavelength_max: Annotated[
        float | None, typer.Option(help="Override max wavelength")
    ] = None,
    workers: Annotated[
        int | None, typer.Option(help="Max parallel CPU worker processes")
    ] = None,
    store_events: Annotated[
        bool | None,
        typer.Option(
            "--events/--no-events",
            help="Keep the event times of flight next to the images, sorted "
            "by pixel, so the integrator can gate each reflection in time. "
            "Default: on for instruments with a moderator distance (L1) in "
            "their settings.",
        ),
    ] = None,
):
    os.makedirs(output_dir, exist_ok=True)
    tasks: list[tuple[str, str]] = []
    for idx, nxs_p in enumerate(nexus_filenames):
        resolved_nxs, _ = _resolve_cli_input(nxs_p, must_exist=False)
        actual_nxs = resolved_nxs or nxs_p
        bn = os.path.basename(actual_nxs).split(".")[0] or f"run_{idx:03d}"
        out_p = os.path.join(output_dir, f"{bn}.reduce.h5")
        if any(existing_out == out_p for _, existing_out in tasks):
            out_p = os.path.join(output_dir, f"{idx:03d}_{bn}.reduce.h5")
        tasks.append((actual_nxs, out_p))
    run_reduce_batch(
        tasks,
        instrument,
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
        max_workers=workers,
        store_events=store_events,
    )


@app.command()
def merge_images(
    input_pattern: Annotated[
        str,
        typer.Argument(
            help="Glob pattern or space-separated list of reduced .h5 files (e.g. 'reduced/*.h5')"
        ),
    ],
    output_filename: Annotated[str, typer.Argument(help="Output master .h5 file")],
    a: float | None = typer.Argument(
        None, help="Unit cell parameter a (optional when --blind-cell)"
    ),
    b: float | None = typer.Argument(
        None, help="Unit cell parameter b (optional when --blind-cell)"
    ),
    c: float | None = typer.Argument(
        None, help="Unit cell parameter c (optional when --blind-cell)"
    ),
    alpha: float | None = typer.Argument(
        None, help="Unit cell parameter alpha (optional when --blind-cell)"
    ),
    beta: float | None = typer.Argument(
        None, help="Unit cell parameter beta (optional when --blind-cell)"
    ),
    gamma: float | None = typer.Argument(
        None, help="Unit cell parameter gamma (optional when --blind-cell)"
    ),
    space_group: str | None = typer.Argument(
        None, help="Space group (e.g. 'P 1'; optional when --blind-symmetry)"
    ),
    cell: Annotated[
        str | None,
        typer.Option(
            "--cell",
            help="Comma-separated a,b,c,alpha,beta,gamma in Angstrom/degrees (alternative to positional arguments).",
        ),
    ] = None,
    space_group_opt: Annotated[
        str | None,
        typer.Option(
            "--space-group",
            help="Space group symbol (alternative to positional space_group when omitting positional cell).",
        ),
    ] = None,
    blind_cell: Annotated[
        bool,
        typer.Option(
            "--blind-cell/--no-blind-cell",
            help="Omit unit cell from merged HDF5 so solve discovers it blindly.",
        ),
    ] = False,
    blind_symmetry: Annotated[
        bool,
        typer.Option(
            "--blind-symmetry/--no-blind-symmetry",
            help="Omit crystal space group from merged HDF5 so solve/symmetry discovery determines it.",
        ),
    ] = False,
    dials: Annotated[bool, typer.Option("--dials", "-dials", help=_DIALS_HELP)] = False,
    dials_prefix: Annotated[
        str | None, typer.Option("--dials-prefix", help=_DIALS_PREFIX_HELP)
    ] = None,
    dials_polychromatic: _DialsPolyOpt = False,
    dials_wavelength: _DialsWavelengthOpt = None,
    shared_pointer_out: Annotated[
        str | None,
        typer.Option(
            "--shared-pointer-out",
            help="Stage merged HDF5 into mandatory SUBHKL_SHARED_DIR and write JSON pointer here.",
        ),
    ] = None,
    source_files: Annotated[
        list[str] | None,
        typer.Option(
            "--source-file",
            help="Raw NeXus file path(s) to record in source_files provenance.",
        ),
    ] = None,
    instrument: Annotated[
        str | None,
        typer.Option(
            "--instrument",
            help="Optional instrument name to stamp into merged HDF5 metadata.",
        ),
    ] = None,
):
    import uuid

    from subhkl.io.shared_storage import (
        get_shared_dir_local,
        publish_shared_artifact,
    )

    if cell:
        c_parts = [float(v.strip()) for v in cell.split(",") if v.strip()]
        if len(c_parts) != 6:
            raise typer.BadParameter(
                "--cell must contain 6 comma-separated values: a,b,c,alpha,beta,gamma"
            )
        a, b, c, alpha, beta, gamma = c_parts
    eff_sg = space_group_opt if space_group_opt is not None else space_group

    clean_src_files = [str(p).strip() for p in (source_files or []) if str(p).strip()]
    tag_hint = ""
    if clean_src_files:
        s0 = os.path.basename(clean_src_files[0]).split(".")[0]
        s1 = os.path.basename(clean_src_files[-1]).split(".")[0]
        tag_hint = s0 if s0 == s1 else f"{s0}_{s1}"

    try:
        if shared_pointer_out:
            # Fail fast before running expensive merge if SUBHKL_SHARED_DIR is unset/unwritable.
            get_shared_dir_local(require=True, create=True)
            local_tmp = os.path.join(
                _get_local_nvme_scratch_dir(),
                f"subhkl_merge_tmp_{uuid.uuid4().hex}.h5",
            )
            local_parent = os.path.dirname(os.path.abspath(local_tmp))
            if local_parent:
                os.makedirs(local_parent, exist_ok=True)
            try:
                run_merge_images(
                    input_pattern,
                    local_tmp,
                    a,
                    b,
                    c,
                    alpha,
                    beta,
                    gamma,
                    eff_sg,
                    blind_cell=blind_cell,
                    blind_symmetry=blind_symmetry,
                )
                if os.path.isfile(local_tmp) and (clean_src_files or instrument):
                    with h5py.File(local_tmp, "r+") as hf:
                        dt_str = h5py.string_dtype(encoding="utf-8")
                        if clean_src_files:
                            if "source_files" in hf:
                                del hf["source_files"]
                            hf.create_dataset(
                                "source_files", data=clean_src_files, dtype=dt_str
                            )
                            if "files" in hf and len(hf["files"]) == len(
                                clean_src_files
                            ):
                                del hf["files"]
                                hf.create_dataset(
                                    "files",
                                    data=[os.path.basename(p) for p in clean_src_files],
                                    dtype=dt_str,
                                )
                        if instrument:
                            hf.attrs["instrument"] = str(instrument)
                        hf.flush()
                # Copy closed local HDF5 to brand-new UUID path, os.fsync + close, THEN publish JSON pointer.
                _shared_local, ptr_doc = publish_shared_artifact(
                    local_tmp,
                    shared_pointer_out,
                    artifact="merged.h5",
                    delete_after_use=False,
                    metadata={
                        "instrument": instrument,
                        "source_files": clean_src_files or None,
                        "tag": tag_hint or None,
                    },
                )
            finally:
                if os.path.exists(local_tmp):
                    os.unlink(local_tmp)
            print(
                f"[subhkl] Staged shared scan -> {ptr_doc['network_path']} (pointer: {shared_pointer_out})",
                flush=True,
            )
            return

        run_merge_images(
            input_pattern,
            output_filename,
            a,
            b,
            c,
            alpha,
            beta,
            gamma,
            eff_sg,
            blind_cell=blind_cell,
            blind_symmetry=blind_symmetry,
        )
        if os.path.isfile(output_filename) and (clean_src_files or instrument):
            with h5py.File(output_filename, "r+") as hf:
                dt_str = h5py.string_dtype(encoding="utf-8")
                if clean_src_files:
                    if "source_files" in hf:
                        del hf["source_files"]
                    hf.create_dataset(
                        "source_files", data=clean_src_files, dtype=dt_str
                    )
                if instrument:
                    hf.attrs["instrument"] = str(instrument)

    except ValueError as e:
        print(str(e))
        raise typer.Exit(code=1)

    _maybe_export_dials(
        dials,
        output_filename,
        output_filename,
        instrument,
        dials_prefix,
        polychromatic=dials_polychromatic,
        wavelength=dials_wavelength,
    )


@app.command("cleanup-shared")
def cleanup_shared_cmd(
    targets: Annotated[
        list[str],
        typer.Argument(
            help="Shared-storage JSON pointer file(s) or shared path(s) to delete."
        ),
    ],
    if_ephemeral: Annotated[
        bool,
        typer.Option(
            "--if-ephemeral",
            help="Only delete pointer targets marked delete_after_use=true (e.g. peak_predictor.h5).",
        ),
    ] = False,
) -> None:
    """Remove shared-filesystem intermediates created by Galaxy runner steps."""
    from subhkl.io.shared_storage import cleanup_shared_artifact

    expanded_targets = [
        part.strip()
        for raw_tgt in targets
        for part in str(raw_tgt or "").split(",")
        if part.strip()
    ]
    for tgt in expanded_targets:
        removed = cleanup_shared_artifact(
            tgt,
            only_if_delete_after_use=if_ephemeral,
        )
        if removed:
            print(f"[subhkl] Deleted shared intermediate for '{tgt}'", flush=True)


_IMAGES_HELP = "Reduced (or merged) HDF5 file holding the image stack the search ran on"
_INSTRUMENT_HELP = (
    "Instrument name. Read from the peaks file when not given; merged image "
    "files do not record it, so pass it if the peaks file predates the change."
)
_OUTPUT_DIR_HELP = "Where to write the plots (default: next to the peaks file)"
_N_SIGMA_HELP = (
    "How many standard deviations out to draw each peak's outline. A peak has "
    "no edge, only a width, so the circle is a choice of contour; 2 sigma "
    "holds about 86% of a 2D Gaussian's flux."
)
_DPI_HELP = (
    "Resolution of the saved plots. The inline plots are written at 600, which "
    "is too heavy to keep for every run of a benchmark sweep."
)


@app.command()
def finder_visualize(
    images_filename: Annotated[
        str,
        typer.Argument(
            help="Finder output HDF5 file (or reduced/merged images HDF5 if two positional arguments are given)"
        ),
    ],
    peaks_filename: Annotated[
        str | None,
        typer.Argument(
            help="Finder output HDF5 file (optional when images are resolved from source or --images)"
        ),
    ] = None,
    images: Annotated[
        str | None,
        typer.Option("--images", help=_IMAGES_HELP),
    ] = None,
    instrument: Annotated[str | None, typer.Option(help=_INSTRUMENT_HELP)] = None,
    output_dir: Annotated[str | None, typer.Option(help=_OUTPUT_DIR_HELP)] = None,
    dpi: Annotated[int, typer.Option(help=_DPI_HELP)] = 150,
    n_sigma: Annotated[float, typer.Option(help=_N_SIGMA_HELP)] = DEFAULT_N_SIGMA,
    max_workers: int | None = None,
    show_progress: bool = True,
    dials: Annotated[bool, typer.Option("--dials", "-dials", help=_DIALS_HELP)] = False,
    dials_prefix: Annotated[
        str | None, typer.Option("--dials-prefix", help=_DIALS_PREFIX_HELP)
    ] = None,
    dials_polychromatic: _DialsPolyOpt = False,
    dials_wavelength: _DialsWavelengthOpt = None,
):
    """
    Redraw the finder's unrolled-detector plots from an existing output file.

    Produces the same '-found.png' per run that 'finder
    --create-visualizations' would have, reading the peak centres and widths
    back out of the peaks file instead of searching the images again. Run the
    finder without visualizations, keep the two HDF5 files, and come back to
    the pictures later.
    """
    if peaks_filename is None and images is not None:
        peaks_filename = images_filename
        images_filename = images
    run_finder_visualize(
        images_filename=images_filename,
        peaks_filename=peaks_filename,
        instrument=instrument,
        output_dir=output_dir,
        dpi=dpi,
        n_sigma=n_sigma,
        max_workers=max_workers,
        show_progress=show_progress,
    )
    # The plots are PNGs; the DIALS files carry the peaks being drawn, named
    # after the peaks file and backed by the images, as `finder --dials` writes.
    _maybe_export_dials(
        dials,
        peaks_filename,
        peaks_filename,
        instrument,
        dials_prefix,
        image_source=images_filename,
        polychromatic=dials_polychromatic,
        wavelength=dials_wavelength,
    )


@app.command()
def integrator_visualize(
    images_filename: Annotated[
        str,
        typer.Argument(
            help="Integrator output HDF5 file (or reduced/merged images HDF5 if two positional arguments are given)"
        ),
    ],
    peaks_filename: Annotated[
        str | None,
        typer.Argument(
            help="Integrator output HDF5 file (optional when images are resolved from source or --images)"
        ),
    ] = None,
    images: Annotated[
        str | None,
        typer.Option("--images", help=_IMAGES_HELP),
    ] = None,
    instrument: Annotated[str | None, typer.Option(help=_INSTRUMENT_HELP)] = None,
    output_dir: Annotated[str | None, typer.Option(help=_OUTPUT_DIR_HELP)] = None,
    dpi: Annotated[int, typer.Option(help=_DPI_HELP)] = 150,
    n_sigma: Annotated[float, typer.Option(help=_N_SIGMA_HELP)] = DEFAULT_N_SIGMA,
    max_workers: int | None = None,
    show_progress: bool = True,
    dials: Annotated[bool, typer.Option("--dials", "-dials", help=_DIALS_HELP)] = False,
    dials_prefix: Annotated[
        str | None, typer.Option("--dials-prefix", help=_DIALS_PREFIX_HELP)
    ] = None,
    dials_polychromatic: _DialsPolyOpt = False,
    dials_wavelength: _DialsWavelengthOpt = None,
):
    """
    Redraw the RBF integrator's unrolled-detector plots from an existing output file.

    Produces the same '-pred.png' per run that 'integrator
    --create-visualizations' would have, drawing each peak at the shape the
    integrator fitted it, without repeating the integration.
    """
    if peaks_filename is None and images is not None:
        peaks_filename = images_filename
        images_filename = images
    run_integrator_visualize(
        images_filename=images_filename,
        peaks_filename=peaks_filename,
        instrument=instrument,
        output_dir=output_dir,
        dpi=dpi,
        n_sigma=n_sigma,
        max_workers=max_workers,
        show_progress=show_progress,
    )
    # As finder-visualize: export the integrated peaks being drawn.
    _maybe_export_dials(
        dials,
        peaks_filename,
        peaks_filename,
        instrument,
        dials_prefix,
        image_source=images_filename,
        polychromatic=dials_polychromatic,
        wavelength=dials_wavelength,
    )


@app.command()
def static_mask(
    output_filename: Annotated[str, typer.Argument(help="Mask HDF5 to write")],
    input_filenames: Annotated[
        list[str],
        typer.Argument(
            help="Reduced/merged HDF5 stacks (images + bank_ids).  Any "
            "number of files, any samples -- what matters is that they come "
            "from the same instrument configuration, because the estimator "
            "keeps what never moves."
        ),
    ],
    peaks: Annotated[
        list[str] | None,
        typer.Option(
            "--peaks",
            help="Finder outputs from an unmasked run, one per input file in "
            "the same order.  Optional: unnecessary when the inputs are a "
            "control experiment without a sample.  Detections whose fit "
            "metrics certify them as genuine (see --peak-deviance-min / "
            "--peak-residual-max) are exonerated: their footprints leave "
            "the static evidence, so a reflection cannot be declared "
            "static however many frames it persists through.",
        ),
    ] = None,
    pooled_peaks: Annotated[
        str | None,
        typer.Option(
            "--pooled-peaks",
            help="Finder output from a run on the per-bank *summed* stack "
            "(see `sum-images`).  Certified detections are exonerated in "
            "every frame of their bank: significance compounds across "
            "frames in the pooled fit, rescuing quasi-static reflections "
            "too faint for any single frame's certificate -- which the "
            "static map, pooling the same frames, would otherwise mask.",
        ),
    ] = None,
    peak_deviance_min: Annotated[
        float,
        typer.Option(
            help="Exoneration needs per-peak deviance above this.  The "
            "default is the chi^2_4 admission level (9.49): the finder's "
            "calibrated false-alarm control already governs evidence above "
            "it, and a higher bar leaves faint genuine peaks -- bright "
            "enough to mask, too faint to certify -- with no route to "
            "exoneration."
        ),
    ] = 9.488,
    peak_residual_max: Annotated[
        float,
        typer.Option(
            help="Exoneration needs residual deviance per DoF below this "
            "(a shape the atom family explains; artifacts fail it)."
        ),
    ] = 2.0,
    peak_clear_nsigmas: Annotated[
        float,
        typer.Option(
            help="Minimum protected radius around an exonerated peak, in "
            "units of its fitted width; brightness extends it further (to "
            "where the peak's own tail falls below the texture threshold)."
        ),
    ] = 3.5,
    min_frames: Annotated[
        int,
        typer.Option(
            help="Banks with fewer frames than this across all inputs stay "
            "fully valid (and are reported): statistics too thin to tell a "
            "peak from a shadow must not silently mask either."
        ),
    ] = 5,
    smooth_sigma: Annotated[
        float, typer.Option(help="Gaussian smoothing of the per-bank median, px.")
    ] = 2.0,
    grad_nmads: Annotated[
        float,
        typer.Option(
            help="Boundary criterion: mask where the smoothed median's "
            "gradient exceeds this many MADs of the panel-wide gradient "
            "(illumination edges, beam-stop shadows)."
        ),
    ] = 8.0,
    texture_factor: Annotated[
        float,
        typer.Option(
            help="Band-pass level criterion, in units of the ambient rate: "
            "mask static structure at scales between the atom footprint and "
            "the background window.  A wide smooth halo vanishes from the "
            "band-pass (the background model follows it, and real peaks "
            "live there); the plume texture and illumination steps remain."
        ),
    ] = 0.15,
    wide_sigma: Annotated[
        float,
        typer.Option(
            help="Long end of the *level* band, px (the glow-texture "
            "scale).  Longer lets plateaus inflate the noise floor and "
            "re-admits dense-diffraction texture."
        ),
    ] = 20.0,
    edge_sigma: Annotated[
        float,
        typer.Option(
            help="Long end of the *contrast* band, px: the scale the "
            "finder's background model can actually follow (its window is "
            "max(15, 5 * max_sigma) px).  Shorter opens a blind gap -- "
            "edges too diffuse for the band yet too sharp for the finder "
            "produced false atoms at 10; their capture saturates at 25."
        ),
    ] = 25.0,
    dilate_px: Annotated[
        int,
        typer.Option(
            help="Dilation of the masked region, px.  Size it to an atom "
            "footprint (~2x the finder's max sigma) so atoms whose tails "
            "rest on the structure are covered."
        ),
    ] = 8,
    static_quantile: Annotated[
        float,
        typer.Option(
            help="Per-pixel quantile across frames that defines the static "
            "map.  Low (default p25) so a dense diffraction pattern cannot "
            "leak into it: a static feature is in every frame and survives "
            "any quantile, a reflection would have to sit still through "
            "more than (100 - q)%% of the scan."
        ),
    ] = 25.0,
    grad_min_frac: Annotated[
        float,
        typer.Option(
            help="Effect-size floor for the boundary criterion, as gradient "
            "per pixel in units of the ambient rate.  Significance (MADs) "
            "alone masks soft genuine variation on flat panels; a real "
            "illumination edge runs percents of ambient per pixel."
        ),
    ] = 0.02,
    dials: Annotated[bool, typer.Option("--dials", "-dials", help=_DIALS_HELP)] = False,
    dials_prefix: Annotated[
        str | None, typer.Option("--dials-prefix", help=_DIALS_PREFIX_HELP)
    ] = None,
    dials_polychromatic: _DialsPolyOpt = False,
    dials_wavelength: _DialsWavelengthOpt = None,
):
    """Build a static-structure mask from frame stacks of one instrument.

    Beam-stop shadows, illumination boundaries and instrument glow are fixed
    in the detector frame while Bragg peaks move with the sample, so the
    per-bank median across enough frames contains the artifacts and none of
    the crystal.  The output is itself a reduced single-frame stack (uint8,
    1 = valid, one frame per physical bank); feed it to the finder as
    --static-mask-file, which maps it onto its input by bank id.
    """
    run_static_mask(
        output_filename=output_filename,
        input_filenames=list(input_filenames),
        peaks_filenames=list(peaks) if peaks else None,
        pooled_peaks_filename=pooled_peaks,
        peak_deviance_min=peak_deviance_min,
        peak_residual_max=peak_residual_max,
        peak_clear_nsigmas=peak_clear_nsigmas,
        min_frames=min_frames,
        smooth_sigma=smooth_sigma,
        grad_nmads=grad_nmads,
        texture_factor=texture_factor,
        wide_sigma=wide_sigma,
        edge_sigma=edge_sigma,
        dilate_px=dilate_px,
        static_quantile=static_quantile,
        grad_min_frac=grad_min_frac,
    )
    # The mask is a one-frame-per-bank image stack carrying the instrument
    # name from its inputs.
    _maybe_export_dials(
        dials,
        output_filename,
        output_filename,
        None,
        dials_prefix,
        polychromatic=dials_polychromatic,
        wavelength=dials_wavelength,
    )


@app.command()
def sum_images(
    output_filename: Annotated[str, typer.Argument(help="Summed HDF5 to write")],
    input_filenames: Annotated[
        list[str],
        typer.Argument(
            help="Reduced/merged HDF5 stacks (images + bank_ids), the same "
            "inputs `static-mask` will see."
        ),
    ],
    dials: Annotated[bool, typer.Option("--dials", "-dials", help=_DIALS_HELP)] = False,
    dials_prefix: Annotated[
        str | None, typer.Option("--dials-prefix", help=_DIALS_PREFIX_HELP)
    ] = None,
    dials_polychromatic: _DialsPolyOpt = False,
    dials_wavelength: _DialsWavelengthOpt = None,
):
    """Sum each bank's deduplicated frames into a one-frame-per-bank stack.

    The companion of `static-mask`: run the finder on the summed stack and
    pass its output back as --pooled-peaks.  Deviance is additive across
    frames, so a quasi-static reflection sitting just below every single
    frame's admission level -- bright enough for the static map to mask,
    too faint for any per-frame certificate -- compounds to certification
    in the pooled fit.  Goniometer angles in the output are placeholders;
    the file exists for peak metrics only, never for indexing.
    """
    run_sum_images(
        output_filename=output_filename,
        input_filenames=list(input_filenames),
    )
    # Like reduce: the summed stack is the output.  Its goniometer angles are
    # placeholders, so the exported scan geometry is not physical.
    _maybe_export_dials(
        dials,
        output_filename,
        output_filename,
        None,
        dials_prefix,
        polychromatic=dials_polychromatic,
        wavelength=dials_wavelength,
    )


@app.command()
def mask_visualize(
    images_filename: Annotated[str, typer.Argument(help=_IMAGES_HELP)],
    mask_filename: Annotated[
        str, typer.Argument(help="Static mask HDF5 (from `static-mask`)")
    ],
    instrument: Annotated[str | None, typer.Option(help=_INSTRUMENT_HELP)] = None,
    output_dir: Annotated[str | None, typer.Option(help=_OUTPUT_DIR_HELP)] = None,
    dpi: Annotated[int, typer.Option(help=_DPI_HELP)] = 600,
    max_workers: int | None = None,
    show_progress: bool = True,
    dials: Annotated[bool, typer.Option("--dials", "-dials", help=_DIALS_HELP)] = False,
    dials_prefix: Annotated[
        str | None, typer.Option("--dials-prefix", help=_DIALS_PREFIX_HELP)
    ] = None,
    dials_polychromatic: _DialsPolyOpt = False,
    dials_wavelength: _DialsWavelengthOpt = None,
):
    """
    Draw the static mask over the frames it applies to.

    The same unrolled-detector rendering as finder-visualize, with masked
    pixels burnt to the top of the intensity scale so they read as solid
    regions against the data.  One `<label>-mask.png` per run.
    """
    run_mask_visualize(
        images_filename=images_filename,
        mask_filename=mask_filename,
        instrument=instrument,
        output_dir=output_dir,
        dpi=dpi,
        max_workers=max_workers,
        show_progress=show_progress,
    )
    # The plots are PNGs; the DIALS files carry the mask being drawn, which is
    # itself a one-frame-per-bank image stack.
    _maybe_export_dials(
        dials,
        mask_filename,
        mask_filename,
        instrument,
        dials_prefix,
        polychromatic=dials_polychromatic,
        wavelength=dials_wavelength,
    )


@app.command()
def indexer_visualize(
    peaks_filename: Annotated[
        str, typer.Argument(help="Indexer (or spherical-index) output HDF5 file")
    ],
    instrument: Annotated[str | None, typer.Option(help=_INSTRUMENT_HELP)] = None,
    output_dir: Annotated[str | None, typer.Option(help=_OUTPUT_DIR_HELP)] = None,
    max_index: Annotated[
        int, typer.Option("--max-index", help="Draw zones [uvw] up to this index")
    ] = 1,
    dpi: Annotated[int, typer.Option(help=_DPI_HELP)] = 600,
    image_index: Annotated[
        int | None,
        typer.Option("--image-index", help="Frame to draw (default: each run's first)"),
    ] = None,
    images: Annotated[
        str | None,
        typer.Option(
            "--images",
            help="Merged images HDF5: render the raw detector counts underneath the zone conics -- the strongest visual check, no peak finder in the loop",
        ),
    ] = None,
    zone_alpha: Annotated[
        float,
        typer.Option(
            "--zone-alpha",
            help="Opacity of the zone conics (0-1).  A good solution puts "
            "the curves ON the spots, where an opaque curve hides the very "
            "agreement it is drawn to show.",
        ),
    ] = 0.5,
    rainbow_html: Annotated[
        str | None,
        typer.Option(
            "--rainbow-html",
            help="Export interactive HTML5/Canvas Rainbow Zones diagnostic widget (Arcade + Pro View)",
        ),
    ] = None,
):
    """
    Draw the low-index Laue zone conics over the measured peaks.

    A zone [uvw] is a great circle of Q directions, hence a conic of spot
    positions per panel: with a correct (U, B) every strong row of spots
    rides a drawn curve, and a systematic offset points at the refinable
    that is wrong -- orientation, a panel, or the goniometer.  One
    unrolled-detector figure per run.
    """
    run_indexer_visualize(
        peaks_filename=peaks_filename,
        instrument=instrument,
        output_dir=output_dir,
        max_index=max_index,
        dpi=dpi,
        image_index=image_index,
        images_filename=images,
        zone_alpha=zone_alpha,
        rainbow_html=rainbow_html,
    )


@app.command("rainbow-visualize")
def rainbow_visualize(
    peaks_filename: Annotated[
        str | None,
        typer.Argument(
            help="Indexer, spherical-index, solve, finder, or merged images HDF5 (optional in --serve mode)"
        ),
    ] = None,
    output_html: Annotated[
        str,
        typer.Option(
            "--output-html",
            "-o",
            help="Destination path for standalone interactive HTML widget",
        ),
    ] = "rainbow_zones.html",
    images: Annotated[
        str | None,
        typer.Option(
            "--images",
            help="Optional merged images HDF5 (*.im.h5) to render raw detector counts on the panels",
        ),
    ] = None,
    projection: Annotated[
        str | None,
        typer.Option(
            "--projection",
            help="Detector projection: 'cylindrical' (CG4D default), 'spherical' (MANDI default), or auto from instrument",
        ),
    ] = None,
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            help="Initial UI mode: 'arcade' (Rainbow Islands / 80s parallax) or 'pro' (Pro View)",
        ),
    ] = "arcade",
    instrument: Annotated[
        str | None,
        typer.Option("--instrument", help="Override instrument name from HDF5"),
    ] = None,
    max_zone_index: Annotated[
        int,
        typer.Option(
            "--max-zone-index",
            min=1,
            help="Generate primitive zones [uvw] with |u|,|v|,|w| <= max-zone-index",
        ),
    ] = 3,
    zone_tolerance_deg: Annotated[
        float,
        typer.Option(
            "--zone-tolerance-deg",
            "--tolerance-deg",
            min=0.05,
            help="Angular half-width [deg] for assigning reflections to a Laue zone",
        ),
    ] = 0.75,
    serve: Annotated[
        bool,
        typer.Option(
            "--serve",
            help="Start live HTTP / Trame server (for NDIP Galaxy / NOVA interactive tools)",
        ),
    ] = False,
    host: Annotated[
        str,
        typer.Option("--host", help="Bind address when --serve is enabled"),
    ] = "0.0.0.0",
    port: Annotated[
        int,
        typer.Option("--port", help="Bind port when --serve is enabled"),
    ] = 8080,
):
    """Export or serve the interactive 'Rainbow Zones' Laue zone GUI (Arcade + Pro View)."""
    from subhkl.viz.rainbow_zones import export_rainbow_widget

    peaks_filename, _ = _resolve_cli_input(peaks_filename, must_exist=False)
    images, _ = _resolve_cli_input(images, must_exist=False)
    extra = {"instrument": instrument} if instrument else {}
    replay_target = peaks_filename or images
    if output_html and replay_target:
        export_rainbow_widget(
            replay_target,
            output_html=output_html,
            images_h5=images,
            projection=projection,
            default_mode=mode,
            max_zone_index=max_zone_index,
            zone_tolerance_deg=zone_tolerance_deg,
            **extra,
        )
    if serve:
        from subhkl.viz.nova_rainbow_view import serve_rainbow_zones

        serve_rainbow_zones(
            replay_h5=replay_target,
            images_h5=images,
            projection=projection,
            host=host,
            port=port,
            default_mode=mode,
            max_zone_index=max_zone_index,
            zone_tolerance_deg=zone_tolerance_deg,
            **extra,
        )
        return None

    out = export_rainbow_widget(
        replay_target,
        output_html,
        images_h5=images,
        projection=projection,
        default_mode=mode,
        max_zone_index=max_zone_index,
        zone_tolerance_deg=zone_tolerance_deg,
        **extra,
    )
    print(f"wrote {out}")
    return out


app.command("parallax-visualize")(rainbow_visualize)


if __name__ == "__main__":
    app()
