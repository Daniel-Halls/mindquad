"""Common helper functions and configuration parsing for Mindquad pipeline."""

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

scripts_dir = Path(workflow.basedir) / "scripts"
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))
root_dir = Path(workflow.basedir).parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

try:
    from mindquad.workflow.scripts.cohort import StudyCohort
except ImportError:
    from cohort import StudyCohort


def is_raw_data_bids() -> bool:
    """Return True if raw_data_dir is already in BIDS format."""
    cohort = StudyCohort(config)
    return cohort.is_bids


def get_raw_data_dir() -> str:
    """Return the raw data directory from configuration."""
    cohort = StudyCohort(config)
    return str(cohort.raw_data_dir)


def get_output_dir() -> str:
    """Return the global output directory prefix from configuration."""
    return str(Path(config.get("output_dir", ".")).resolve())


def get_scripts_dir() -> str:
    """Return the absolute path to the workflow scripts directory."""
    return str(Path(workflow.basedir) / "scripts")


def get_bids_dir() -> str:
    """Return the BIDS dataset root directory from configuration."""
    cohort = StudyCohort(config)
    if cohort.is_bids:
        bids_cfg = config.get("bids_dir")
        if not bids_cfg or bids_cfg == "bids":
            return str(cohort.raw_data_dir.resolve())
        bids_path = Path(bids_cfg)
        if not bids_path.is_absolute():
            bids_path = Path(get_output_dir()) / bids_path
        if bids_path.resolve() == cohort.raw_data_dir.resolve() or bids_path.exists():
            return str(bids_path.resolve())
        return str(cohort.raw_data_dir.resolve())
    return str((Path(get_output_dir()) / config.get("bids_dir", "bids")).resolve())


def is_pipeline_enabled(name: str) -> bool:
    """Check if a pipeline module is enabled in configuration.

    Args:
        name: Module name (e.g., 'mriqc', 'fastsurfer', 'fmriprep', 'brc_dmri', 'mrs', 'hcp').

    Returns:
        bool: True if module is enabled (defaults to True unless explicitly disabled).
    """
    sec = config.get(name)
    if sec is False:
        return False
    if isinstance(sec, dict):
        return bool(sec.get("enabled", True))
    return True


def get_derivatives_dir() -> str:
    """Return the root derivatives directory from configuration."""
    return str(Path(get_output_dir()).resolve() / config.get("derivatives_dir", "derivatives"))


def get_mriqc_dir() -> str:
    """Return the MRIQC derivatives output directory path."""
    return str(Path(get_derivatives_dir()).resolve() / "mriqc")


def get_work_dir() -> str:
    """Return the intermediate working directory from configuration."""
    return str(Path(get_output_dir()) / config.get("work_dir", "work"))


def get_tmp_dir() -> str:
    """Return the project-local temporary directory path."""
    return str(Path(get_output_dir()) / config.get("tmp_dir", ".tmp"))


def get_mriqc_modalities() -> str:
    """Return space-separated list of MRIQC modalities from config."""
    modalities = (config.get("mriqc") or {}).get(
        "modalities", ["T1w", "bold"]
    )
    if isinstance(modalities, str):
        return modalities
    return " ".join(modalities)


def get_mriqc_threads() -> int:
    """Return configured MRIQC thread count.

    Returns
    --------
        int: integer object
            Configured number of threads for MRIQC.
    """
    return int((config.get("mriqc") or {}).get("threads", 2))


def get_mriqc_mem_gb() -> int:
    """Return configured MRIQC memory limit in GB.

    Returns
    --------
        int: integer object
            Configured memory limit in gigabytes for MRIQC.
    """
    return int((config.get("mriqc") or {}).get("mem_gb", 8))


def get_bids_threads() -> int:
    """Return configured BIDS setup thread count."""
    return int((config.get("bids") or {}).get("threads", 2))


def get_mriqc_extra_args() -> str:
    """Return extra CLI flags for MRIQC from config."""
    default_args = "--verbose-reports --no-sub --notrack"
    return str((config.get("mriqc") or {}).get("args", default_args))


def get_subjects() -> List[str]:
    """Retrieve list of subject folder names from config or filesystem.

    Returns:
        List of subject directory identifiers.
    """
    cohort = StudyCohort(config)
    return cohort.subjects


def get_bids_subject_label(raw_subject: str) -> str:
    """Map raw subject folder name to sanitized BIDS subject label.

    Args:
        raw_subject: Raw subject directory name.

    Returns:
        Sanitized BIDS subject label (without 'sub-' prefix).
    """
    cohort = StudyCohort(config)
    return cohort.get_bids_subject_label(raw_subject)


def get_bids_subjects() -> List[str]:
    """Retrieve list of all sanitized BIDS subject labels.

    Returns:
        List of BIDS subject labels without 'sub-' prefix.
    """
    cohort = StudyCohort(config)
    return cohort.bids_subjects


def get_raw_subject_dir(wildcards: Any) -> str:
    """Resolve raw DICOM directory path for a subject wildcard.

    Args:
        wildcards: Snakemake rule wildcards containing 'subject'.

    Returns:
        Path to subject's raw DICOM directory.
    """
    cohort = StudyCohort(config)
    subject_wildcard = wildcards.subject
    if cohort.is_bids and (cohort.raw_data_dir / f"sub-{subject_wildcard}").exists():
        return str(cohort.raw_data_dir / f"sub-{subject_wildcard}")

    mapping: Dict[str, Any] = config.get("subject_mapping") or {}
    reverse_mapping: Dict[str, str] = {}
    for sub_item in cohort.subjects:
        bids_label = cohort.get_bids_subject_label(sub_item)
        if bids_label not in reverse_mapping:
            reverse_mapping[bids_label] = sub_item
    for map_key in mapping:
        bids_label = cohort.get_bids_subject_label(str(map_key))
        if bids_label not in reverse_mapping:
            reverse_mapping[bids_label] = str(map_key)

    raw_name = reverse_mapping.get(subject_wildcard, subject_wildcard)
    candidate = cohort.raw_data_dir / raw_name
    if not candidate.exists() and (cohort.raw_data_dir / f"sub-{raw_name}").exists():
        return str(cohort.raw_data_dir / f"sub-{raw_name}")
    return str(candidate)


def get_raw_dir_by_name(wildcards: Any) -> str:
    """Resolve raw acquisition directory path for a raw_subject wildcard.

    Args:
        wildcards: Snakemake rule wildcards containing 'raw_subject'.

    Returns:
        Path to raw acquisition directory.
    """
    cohort = StudyCohort(config)
    raw_name = wildcards.raw_subject
    candidate = cohort.raw_data_dir / raw_name
    if not candidate.exists() and (cohort.raw_data_dir / f"sub-{raw_name}").exists():
        return str(cohort.raw_data_dir / f"sub-{raw_name}")
    return str(candidate)


def get_raw_session_label(raw_name: str) -> Optional[str]:
    """Get the session label for a raw subject directory name.

    Args:
        raw_name: Raw subject directory name.

    Returns:
        Session label string without 'ses-' or None.
    """
    cohort = StudyCohort(config)
    return cohort.get_bids_session_label(raw_name)


def get_organized_raw_markers_for_subject(wildcards: Any) -> List[str]:
    """Get list of .bids_organized markers for all raw directories of this subject.

    Args:
        wildcards: Snakemake rule wildcards containing 'subject'.

    Returns:
        List of paths to .bids_organized marker files.
    """
    cohort = StudyCohort(config)
    raw_names = cohort.get_raw_subjects_for_bids_subject(wildcards.subject)
    work_dir = get_work_dir()
    return [f"{work_dir}/raw/{raw_name}/.bids_organized" for raw_name in raw_names]



def get_fastsurfer_dir() -> str:
    """Return the FastSurfer derivatives output directory path."""
    return str(Path(get_derivatives_dir()) / "fastsurfer")


def get_fastsurfer_threads() -> int:
    """Return configured FastSurfer thread count capped at 2."""
    configured_threads = int((config.get("fastsurfer") or {}).get("threads", 2))
    return configured_threads


def get_fastsurfer_device() -> str:
    """Return configured computing device for FastSurfer."""
    return str((config.get("fastsurfer") or {}).get("device", "cpu"))


def get_fastsurfer_license() -> str:
    """Return configured FreeSurfer license file path if provided."""
    configured_license = (config.get("fastsurfer") or {}).get("fs_license")
    if not configured_license:
        configured_license = (
            config.get("fs_license")
            or (config.get("fmriprep") or {}).get("fs_license")
            or ""
        )
    return str(configured_license)


def get_fastsurfer_extra_args() -> str:
    """Return extra CLI flags for FastSurfer from configuration."""
    return str((config.get("fastsurfer") or {}).get("args", ""))


def get_t1w_image(wildcards: Any) -> str:
    """Resolve T1w anatomical image path for a given subject wildcard.

    Args:
        wildcards: Snakemake wildcards containing 'subject'.

    Returns:
        Path to structural T1w NIfTI image.
    """
    subject_label = str(wildcards.subject).replace("sub-", "").strip()
    bids_root = Path(get_bids_dir())
    sub_dir = bids_root / f"sub-{subject_label}"
    anat_dirs = [sub_dir / "anat"] + sorted(sub_dir.glob("ses-*/anat"))
    standard_t1 = sub_dir / "anat" / f"sub-{subject_label}_T1w.nii.gz"

    if standard_t1.exists():
        return str(standard_t1)

    for a_dir in anat_dirs:
        if a_dir.exists():
            for pattern in ["*T1w*.nii.gz", "*T1w*.nii"]:
                matches = sorted(a_dir.glob(pattern))
                if matches:
                    return str(matches[0])

    return str(standard_t1)


def get_t2w_image(wildcards: Any) -> str:
    """Resolve T2w (or FLAIR) anatomical image path for a given subject wildcard.

    Args:
        wildcards: Snakemake wildcards containing 'subject'.

    Returns:
        Path to structural T2w or FLAIR NIfTI image.
    """
    subject_label = str(wildcards.subject).replace("sub-", "").strip()
    bids_root = Path(get_bids_dir())
    sub_dir = bids_root / f"sub-{subject_label}"
    anat_dirs = [sub_dir / "anat"] + sorted(sub_dir.glob("ses-*/anat"))
    standard_t2 = sub_dir / "anat" / f"sub-{subject_label}_T2w.nii.gz"
    standard_flair = sub_dir / "anat" / f"sub-{subject_label}_FLAIR.nii.gz"

    if standard_t2.exists():
        return str(standard_t2)
    if standard_flair.exists():
        return str(standard_flair)

    for anat_dir in anat_dirs:
        if anat_dir.exists():
            for file_entry in sorted(anat_dir.iterdir()):
                if "t2w" in file_entry.name.lower() and file_entry.name.endswith((".nii", ".nii.gz")):
                    return str(file_entry)
            for file_entry in sorted(anat_dir.iterdir()):
                if "flair" in file_entry.name.lower() and file_entry.name.endswith((".nii", ".nii.gz")):
                    return str(file_entry)

    return str(standard_t2)


def get_fmriprep_dir() -> str:
    """Return the fMRIPrep derivatives output directory path."""
    return str(Path(get_derivatives_dir()) / "fmriprep")


def get_fmriprep_threads() -> int:
    """Return configured fMRIPrep thread count capped at 2."""
    configured_threads = int((config.get("fmriprep") or {}).get("threads", 2))
    return configured_threads


def get_fmriprep_mem_mb() -> int:
    """Return configured fMRIPrep memory limit in MB."""
    return int((config.get("fmriprep") or {}).get("mem_mb", 8000))


def get_fmriprep_output_spaces() -> str:
    """Return space-separated string of fMRIPrep output spaces from config."""
    spaces = (config.get("fmriprep") or {}).get(
        "output_spaces", ["MNI152NLin2009cAsym:res-2", "fsaverage5"]
    )
    if isinstance(spaces, list):
        return " ".join(spaces)
    return str(spaces)


def get_fmriprep_cifti_output() -> str:
    """Return configured CIFTI output resolution for fMRIPrep."""
    return str((config.get("fmriprep") or {}).get("cifti_output", "91k"))


def get_fmriprep_fs_subjects_dir() -> str:
    """Return FreeSurfer/FastSurfer subjects directory for fMRIPrep."""
    fs_dir = (config.get("fmriprep") or {}).get("fs_subjects_dir", get_fastsurfer_dir())
    if not __import__("pathlib").Path(fs_dir).is_absolute():
        fs_dir = str(__import__("pathlib").Path(get_output_dir()) / fs_dir)
    return str(__import__("pathlib").Path(fs_dir).resolve())


def get_fmriprep_fs_license() -> str:
    """Return FreeSurfer license file path for fMRIPrep."""
    return str(
        (config.get("fmriprep") or {}).get("fs_license", get_fastsurfer_license())
    )


def get_fmriprep_extra_args() -> str:
    """Return extra CLI flags for fMRIPrep from configuration."""
    default_args = "--skip-bids-validation --notrack"
    return str((config.get("fmriprep") or {}).get("args", default_args))


def get_brc_dmri_dir() -> str:
    """Return the BRC dMRI derivatives output directory path."""
    return str(Path(get_derivatives_dir()) / "brc_dmri")


def get_brc_dmri_threads() -> int:
    """Return configured BRC dMRI thread count."""
    default_threads = int(config.get("threads", 2))
    return int((config.get("brc_dmri") or {}).get("threads", default_threads))


def get_brc_dmri_echospacing() -> str:
    """Return optional echo spacing override in seconds for BRC dMRI."""
    val = (config.get("brc_dmri") or {}).get("echospacing", "")
    return "" if val is None else str(val)


def get_brc_dmri_pe_dir() -> str:
    """Return optional phase encoding axis override for BRC dMRI."""
    val = (config.get("brc_dmri") or {}).get("pe_dir", "")
    return "" if val is None else str(val)


def get_brc_dmri_p_im() -> int:
    """Return configured in-plane parallel imaging factor for BRC dMRI."""
    return int((config.get("brc_dmri") or {}).get("p_im", 1))


def get_brc_dmri_cm_flag() -> int:
    """Return configured CombineMatchedFlag for BRC dMRI eddy postproc."""
    return int((config.get("brc_dmri") or {}).get("cm_flag", 2))


def get_brc_dmri_b0dist() -> int:
    """Return minimum volume spacing between extracted b0 volumes."""
    return int((config.get("brc_dmri") or {}).get("b0dist", 150))


def get_brc_dmri_b0maxbval() -> int:
    """Return maximum b-value threshold classified as b0."""
    return int((config.get("brc_dmri") or {}).get("b0maxbval", 50))


def get_brc_dmri_dtimaxshell() -> int:
    """Return maximum b-value shell used for DTI fitting."""
    return int((config.get("brc_dmri") or {}).get("dtimaxshell", 1500))


def get_brc_dmri_mppca() -> str:
    """Return whether MP-PCA denoising is enabled ('true' or 'false')."""
    enabled = bool((config.get("brc_dmri") or {}).get("mppca", False))
    return "true" if enabled else "false"


def get_brc_dmri_unring() -> str:
    """Return whether Gibbs unringing is enabled ('true' or 'false')."""
    enabled = bool((config.get("brc_dmri") or {}).get("unring", False))
    return "true" if enabled else "false"


def get_brc_dmri_qc() -> str:
    """Return whether eddy_quad QC is enabled ('true' or 'false')."""
    enabled = bool((config.get("brc_dmri") or {}).get("qc", True))
    return "true" if enabled else "false"


def get_brc_dmri_slice2vol() -> str:
    """Return whether slice-to-volume motion correction is enabled."""
    enabled = bool((config.get("brc_dmri") or {}).get("slice2vol", False))
    return "true" if enabled else "false"


def get_brc_dmri_movebysusceptibility() -> str:
    """Return whether move-by-susceptibility estimation is enabled."""
    enabled = bool(
        (config.get("brc_dmri") or {}).get("movebysusceptibility", False)
    )
    return "true" if enabled else "false"


def get_brc_dmri_hires() -> str:
    """Return whether high-resolution processing mode is enabled."""
    enabled = bool((config.get("brc_dmri") or {}).get("hires", False))
    return "true" if enabled else "false"


def get_brc_dmri_use_topup() -> str:
    """Return optional path to precomputed topup directory."""
    val = (config.get("brc_dmri") or {}).get("use_topup", "")
    return "" if val is None else str(val)


def get_brc_dmri_brc_dir() -> str:
    """Return optional BRC_pipeline installation root directory override."""
    val = (config.get("brc_dmri") or {}).get("brc_dir", "")
    return "" if val is None else str(val)


def is_brc_dmri_reg_enabled() -> bool:
    """Return True if BRC Part 4 diffusion-to-T1/MNI registration is enabled."""
    if not is_pipeline_enabled("brc_dmri"):
        return False
    return bool((config.get("brc_dmri") or {}).get("reg", False))


def get_brc_dmri_struct_source() -> str:
    """Return structural bridge source ('fastsurfer' or 'synthseg')."""
    raw = str(
        (config.get("brc_dmri") or {}).get("struct_source", "fastsurfer")
    ).strip().lower()
    if raw == "fastsurfer" and not is_pipeline_enabled("fastsurfer"):
        return "synthseg"
    return raw


def get_brc_dmri_synthseg_fast() -> str:
    """Return whether SynthSeg --fast flag is enabled ('true' or 'false')."""
    enabled = bool((config.get("brc_dmri") or {}).get("synthseg_fast", True))
    return "true" if enabled else "false"


def get_brc_dmri_reg_dof() -> int:
    """Return configured FLIRT/BBR degrees of freedom for diff_reg.sh."""
    return int((config.get("brc_dmri") or {}).get("reg_dof", 6))


def get_brc_dmri_synthseg_env_cmd() -> str:
    """Return optional module load command for mri_synthseg."""
    if get_brc_dmri_struct_source() != "synthseg":
        return "true;"
    load_val = (config.get("brc_dmri") or {}).get(
        "synthseg_load", "extension/imaging freesurfer-img/7.4.1"
    )
    if not load_val:
        return "true;"
    modules = str(load_val).strip().split()
    if not modules:
        return "true;"
    cmds = [f"module load {mod} 2>/dev/null || true" for mod in modules]
    return "set +u; " + "; ".join(cmds) + "; set -u;"


def get_coregistration_dir() -> str:
    """Return the Coregistration derivatives output directory path."""
    return str(Path(get_derivatives_dir()) / "coregistration")


def get_coregistration_threads() -> int:
    """Return configured Coregistration thread count capped at 2."""
    configured_threads = int(
        (config.get("coregistration") or {}).get("threads", 2)
    )
    return configured_threads


def get_coregistration_tool() -> str:
    """Return configured coregistration backend tool ('dipy' or 'ants')."""
    return str((config.get("coregistration") or {}).get("tool", "dipy"))


def get_coregistration_metric() -> str:
    """Return configured similarity metric for diffeomorphic registration."""
    return str((config.get("coregistration") or {}).get("metric", "CC"))


def get_coregistration_transform_type() -> str:
    """Return configured transformation model for coregistration."""
    return str((config.get("coregistration") or {}).get("transform_type", "syn"))


def get_coregistration_step_length() -> float:
    """Return configured optimization step length for coregistration."""
    return float((config.get("coregistration") or {}).get("step_length", 0.25))


def get_coregistration_extra_args() -> str:
    """Return extra CLI flags for coregistration from configuration."""
    return str((config.get("coregistration") or {}).get("args", ""))


def get_coregistered_t2w_image(wildcards: Any) -> str:
    """Resolve coregistered T2w anatomical image path for a given subject wildcard.

    Args:
        wildcards: Snakemake wildcards containing 'subject'.

    Returns:
        Path to coregistered T2w NIfTI image or raw T2w image fallback.
    """
    subject_label = str(wildcards.subject).replace("sub-", "").strip()
    coreg_dir = Path(get_coregistration_dir()) / f"sub-{subject_label}" / "anat"
    warped_t2 = (
        coreg_dir / f"sub-{subject_label}_space-T1w_desc-coreg_T2w.nii.gz"
    )
    if warped_t2.exists():
        return str(warped_t2)
    return str(get_t2w_image(wildcards))


def get_hcp_dir() -> str:
    """Return the HCP derivatives output directory path."""
    return str(Path(get_derivatives_dir()) / "hcp")


def get_hcp_threads() -> int:
    """Return configured HCP processing thread count capped at 2."""
    configured_threads = int((config.get("hcp") or {}).get("threads", 2))
    return configured_threads


def get_hcp_processing_mode() -> str:
    """Return configured HCP processing mode ('HCPStyleData' or 'LegacyStyleData')."""
    return str((config.get("hcp") or {}).get("processing_mode", "HCPStyleData"))


def get_hcp_reg_name() -> str:
    """Return configured HCP surface registration name ('MSMSulc' or 'FS')."""
    return str((config.get("hcp") or {}).get("reg_name", "MSMSulc"))


def get_hcp_grayordinates_res() -> int:
    """Return configured HCP grayordinates resolution in mm."""
    return int((config.get("hcp") or {}).get("grayordinates_res", 2))


def get_hcp_hires_mesh() -> int:
    """Return configured high-resolution standard mesh vertex count in k."""
    return int((config.get("hcp") or {}).get("hires_mesh", 164))


def get_hcp_low_res_mesh() -> int:
    """Return configured low-resolution standard mesh vertex count in k."""
    return int((config.get("hcp") or {}).get("low_res_mesh", 32))


def get_hcp_thickness_regression() -> str:
    """Return configured HCP thickness regression method ('BOTH', 'OLD', 'NEW')."""
    return str((config.get("hcp") or {}).get("thickness_regression", "BOTH"))


def get_hcp_surf_atlas_dir() -> str:
    """Return configured surface atlas templates directory path if set."""
    return str((config.get("hcp") or {}).get("surf_atlas_dir", ""))


def get_hcp_grayordinates_dir() -> str:
    """Return configured grayordinates templates directory path if set."""
    return str((config.get("hcp") or {}).get("grayordinates_dir", ""))


def get_hcp_subcort_gray_labels() -> str:
    """Return configured FreeSurfer subcortical gray label LUT path if set."""
    return str((config.get("hcp") or {}).get("subcort_gray_labels", ""))


def get_hcp_freesurfer_labels() -> str:
    """Return configured FreeSurfer all labels LUT path if set."""
    return str((config.get("hcp") or {}).get("freesurfer_labels", ""))


def get_hcp_ref_myelin_maps() -> str:
    """Return configured group myelin reference map path if set."""
    return str((config.get("hcp") or {}).get("ref_myelin_maps", ""))


def get_hcp_extra_args() -> str:
    """Return extra CLI flags for HCP PostFreeSurfer from configuration."""
    return str((config.get("hcp") or {}).get("args", ""))


def get_mrs_dir() -> str:
    """Return the MRS derivatives output directory path."""
    return str(Path(get_derivatives_dir()) / "mrs")


def get_mrs_threads() -> int:
    """Return configured MRS thread count capped at 2."""
    configured_threads = int((config.get("mrs") or {}).get("threads", 2))
    return configured_threads


def get_mrs_basis() -> str:
    """Return configured basis set path for MRS fitting."""
    return str((config.get("mrs") or {}).get("basis", ""))


def get_mrs_fit_algorithm() -> str:
    """Return configured MRS fitting algorithm ('Newton' or 'MH')."""
    return str((config.get("mrs") or {}).get("fit_algorithm", "Newton"))


def get_mrs_ppm_range() -> str:
    """Return space-separated min and max ppm range for MRS fitting."""
    ppm = (config.get("mrs") or {}).get("ppm_range", [0.2, 4.2])
    if isinstance(ppm, (list, tuple)) and len(ppm) == 2:
        return f"{ppm[0]} {ppm[1]}"
    return str(ppm)


def get_mrs_ppm_min() -> float:
    """Return lower bound ppm value for MRS fitting."""
    ppm = (config.get("mrs") or {}).get("ppm_range", [0.2, 4.2])
    if isinstance(ppm, (list, tuple)) and len(ppm) >= 1:
        return float(ppm[0])
    return 0.2


def get_mrs_ppm_max() -> float:
    """Return upper bound ppm value for MRS fitting."""
    ppm = (config.get("mrs") or {}).get("ppm_range", [0.2, 4.2])
    if isinstance(ppm, (list, tuple)) and len(ppm) >= 2:
        return float(ppm[1])
    return 4.2


def get_mrs_baseline_order() -> int:
    """Return configured polynomial baseline order for MRS fitting."""
    return int((config.get("mrs") or {}).get("baseline_order", 2))


def get_mrs_internal_reference() -> str:
    """Return internal reference metabolite name (e.g. 'Cr', 'tCr')."""
    return str((config.get("mrs") or {}).get("internal_reference", "Cr"))


def get_mrs_extra_args() -> str:
    """Return extra CLI flags for MRS processing from configuration."""
    return str((config.get("mrs") or {}).get("args", ""))


def get_mrs_svs_image(wildcards: Any) -> str:
    """Resolve MRS SVS NIfTI image path for a given subject wildcard.

    Args:
        wildcards: Snakemake wildcards containing 'subject'.

    Returns:
        Path to SVS NIfTI image file.
    """
    subject_label = str(wildcards.subject).replace("sub-", "").strip()
    bids_root = Path(get_bids_dir())
    sub_dir = bids_root / f"sub-{subject_label}"
    mrs_dirs = [sub_dir / "mrs"] + sorted(sub_dir.glob("ses-*/mrs"))
    standard_svs = sub_dir / "mrs" / f"sub-{subject_label}_svs.nii.gz"

    if standard_svs.exists():
        return str(standard_svs)

    for m_dir in mrs_dirs:
        if m_dir.exists():
            for pattern in [
                "*svs*.nii.gz",
                "*svs*.nii",
                "*mrs*.nii.gz",
                "*mrs*.nii",
            ]:
                matches = sorted(m_dir.glob(pattern))
                if matches:
                    return str(matches[0])

    return str(standard_svs)


def get_mrs_water_ref_image(wildcards: Any) -> str:
    """Resolve MRS water reference NIfTI image path for a given subject wildcard.

    Args:
        wildcards: Snakemake wildcards containing 'subject'.

    Returns:
        Path to water reference NIfTI image or empty string if not found.
    """
    subject_label = str(wildcards.subject).replace("sub-", "").strip()
    bids_root = Path(get_bids_dir())
    sub_dir = bids_root / f"sub-{subject_label}"
    mrs_dirs = [sub_dir / "mrs"] + sorted(sub_dir.glob("ses-*/mrs"))
    standard_ref = sub_dir / "mrs" / f"sub-{subject_label}_ref.nii.gz"

    if standard_ref.exists():
        return str(standard_ref)

    for m_dir in mrs_dirs:
        if m_dir.exists():
            for pattern in [
                "*ref*.nii.gz",
                "*ref*.nii",
                "*water*.nii.gz",
                "*wref*.nii.gz",
                "*h2o*.nii.gz",
            ]:
                matches = sorted(m_dir.glob(pattern))
                if matches:
                    return str(matches[0])

    return ""




def get_root_mounts(*paths: str) -> str:
    """Detect and return unique root directories from a list of paths for Singularity bindings."""
    roots = set()
    for path_str in paths:
        resolved_path = Path(path_str).resolve()
        if len(resolved_path.parts) > 1:
            roots.add(f"/{resolved_path.parts[1]}")
    if not roots:
        return ""
    return ",".join(f"{root_path}:{root_path}" for root_path in roots)

def _extract_load_components(load_val: Any) -> Tuple[str, str]:
    """Extract (module_string, file_path) from a load configuration value, supporting .sif and .sh."""
    if not load_val:
        return "", ""
        
    if isinstance(load_val, list):
        modules = []
        file_path = ""
        for item in load_val:
            s_item = str(item).strip()
            if s_item.endswith(".sif") or s_item.endswith(".sh"):
                file_path = s_item
            else:
                modules.append(s_item)
        return " ".join(modules), file_path
        
    load_str = str(load_val)
    if (load_str.endswith(".sif") or load_str.endswith(".sh")) and " " not in load_str.strip():
        return "", load_str.strip()
        
    import re
    match = re.search(r'(\S+\.(?:sif|sh))', load_str)
    if match:
        file_path = match.group(1)
        module_str = load_str.replace(file_path, "").strip()
        return module_str, file_path
        
    return load_str, ""

def get_tool_env_cmd(tool_name: str) -> str:
    """Return environment preparation command (e.g., module load) for a tool."""
    tool_cfg = config.get(tool_name) or {}
    load_val = tool_cfg.get("load") or tool_cfg.get("module")

    module_str, sif_path = _extract_load_components(load_val)

    cmd_parts = []

    if sif_path and sif_path.endswith(".sif"):
        container_load = (config.get("container") or {}).get("load")
        if container_load:
            cmd_parts.append(
                f"module load {container_load} 2>/dev/null || true"
            )

    if module_str:
        cleaned_str = module_str.strip()
        # Handle multiple statements separated by ';'
        statement_items = [
            chunk.strip()
            for chunk in cleaned_str.split(";")
            if chunk.strip()
        ]
        for statement in statement_items:
            if statement.startswith("source "):
                cmd_parts.append(f"{statement} 2>/dev/null || true")
            elif "||" in statement or ">" in statement:
                cmd_parts.append(f"{statement} 2>/dev/null || true")
            elif statement.startswith("module load "):
                modules = statement[len("module load "):].strip().split()
                for mod_name in modules:
                    cmd_parts.append(
                        f"module load {mod_name} 2>/dev/null || true"
                    )
            else:
                for mod_name in statement.split():
                    cmd_parts.append(
                        f"module load {mod_name} 2>/dev/null || true"
                    )

    if not cmd_parts:
        return "true;"

    return "set +u; " + "; ".join(cmd_parts) + "; set -u;"


def get_tool_executable(tool_name: str, default_bin: str) -> str:
    """Return the executable string, auto-wrapping in container engine if a .sif is provided,
    or returning custom script/executable if configured."""
    tool_cfg = config.get(tool_name) or {}
    custom_exe = (
        tool_cfg.get("executable")
        or tool_cfg.get("script")
        or tool_cfg.get("bin")
    )
    if custom_exe:
        return str(custom_exe)

    load_val = tool_cfg.get("load") or tool_cfg.get("sif")
    _, target_path = _extract_load_components(load_val)

    if target_path:
        if target_path.endswith(".sif"):
            engine_cmd = (config.get("container") or {}).get(
                "command", "singularity"
            )
            out_dir = Path(get_output_dir()).resolve()
            bids_dir = Path(get_bids_dir()).resolve()

            mount_paths = [str(out_dir), str(bids_dir)]

            binds = get_root_mounts(*mount_paths)
            bind_arg = f"-B {binds}" if binds else ""
            return f"{engine_cmd} run --cleanenv {bind_arg} {target_path}"
        elif target_path.endswith(".sh") or Path(target_path).is_file():
            return target_path

    return default_bin
