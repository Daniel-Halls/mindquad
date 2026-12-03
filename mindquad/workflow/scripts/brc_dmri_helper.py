"""Helper module for BRC diffusion MRI preprocessing and DTI fitting."""

import argparse
from dataclasses import asdict, dataclass
from enum import Enum
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, ClassVar, Dict, List, Optional, Tuple


class BRCDMRIStage(Enum):
    """Supported execution stages for the BRC diffusion pipeline."""

    PART1 = "part1"
    PART2 = "part2"
    PART3 = "part3"
    STRUCT_BRIDGE = "struct_bridge"
    PART4 = "part4"

    @classmethod
    def from_value(cls, value: Any) -> "BRCDMRIStage":
        """Convert a string or enum instance into a BRCDMRIStage value.

        Parameters
        ------------
        value: Any
            Stage name string or BRCDMRIStage enum instance.

        Returns
        --------
            BRCDMRIStage: BRCDMRIStage enum member
                Validated execution stage enum member.
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            clean_val = value.strip().lower()
            for item in cls:
                if item.value == clean_val:
                    return item
            allowed = sorted(item.value for item in cls)
            raise ValueError(
                f"Unsupported BRC dMRI stage '{value}'. Allowed: {allowed}"
            )
        raise ValueError(f"Invalid BRC dMRI stage type: {type(value)}")


class BRCDMRIPhaseEncodingAxis(Enum):
    """Supported phase encoding axis codes for BRC dMRI_preproc.sh."""

    LR_RL = 1
    AP_PA = 2

    @classmethod
    def from_value(cls, value: Any) -> "BRCDMRIPhaseEncodingAxis":
        """Convert an integer, string, or enum to BRCDMRIPhaseEncodingAxis.

        Parameters
        ------------
        value: Any
            Axis code (1 or 2), label ('LR', 'RL', 'AP', 'PA', 'i', 'j'),
            or BRCDMRIPhaseEncodingAxis instance.

        Returns
        --------
            BRCDMRIPhaseEncodingAxis: BRCDMRIPhaseEncodingAxis enum member
                Validated phase encoding axis enum member.
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, bool):
            raise ValueError(f"Invalid phase encoding axis type: {type(value)}")
        if isinstance(value, int):
            if value == 1:
                return cls.LR_RL
            if value == 2:
                return cls.AP_PA
            raise ValueError(
                f"Unsupported phase encoding axis '{value}'. Allowed: [1, 2]"
            )
        if isinstance(value, str):
            clean_val = value.strip().lower()
            if clean_val in ("1", "lr", "rl", "lr/rl", "rl/lr", "i", "i-"):
                return cls.LR_RL
            if clean_val in ("2", "ap", "pa", "ap/pa", "pa/ap", "j", "j-"):
                return cls.AP_PA
            raise ValueError(
                f"Unsupported phase encoding axis '{value}'. "
                "Allowed: 1 (LR/RL) or 2 (AP/PA)"
            )
        raise ValueError(f"Invalid phase encoding axis type: {type(value)}")


class BRCDMRICombineMatchedFlag(Enum):
    """Supported CombineMatchedFlag values for BRC eddy post-processing."""

    ALL_WITH_COMBINED = 0
    MATCHED_COMBINED = 1
    ALL_UNCOMBINED = 2

    @classmethod
    def from_value(cls, value: Any) -> "BRCDMRICombineMatchedFlag":
        """Convert an integer, string, or enum to BRCDMRICombineMatchedFlag.

        Parameters
        ------------
        value: Any
            CombineMatchedFlag value (0, 1, or 2) or enum instance.

        Returns
        --------
            BRCDMRICombineMatchedFlag: BRCDMRICombineMatchedFlag enum member
                Validated CombineMatchedFlag enum member.
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, bool):
            raise ValueError(
                f"Invalid combine matched flag type: {type(value)}"
            )
        try:
            int_val = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid combine matched flag '{value}'. Allowed: [0, 1, 2]"
            ) from exc
        for item in cls:
            if item.value == int_val:
                return item
        raise ValueError(
            f"Unsupported combine matched flag '{value}'. Allowed: [0, 1, 2]"
        )


class BRCDMRIStructSource(Enum):
    """Supported structural segmentation sources for BRC --reg bridge."""

    FASTSURFER = "fastsurfer"
    SYNTHSEG = "synthseg"

    @classmethod
    def from_value(cls, value: Any) -> "BRCDMRIStructSource":
        """Convert a string or enum to BRCDMRIStructSource.

        Parameters
        ------------
        value: Any
            Source name string ('fastsurfer' or 'synthseg') or enum.

        Returns
        --------
            BRCDMRIStructSource: BRCDMRIStructSource enum member
                Validated structural segmentation source enum member.
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            clean_val = value.strip().lower()
            for item in cls:
                if item.value == clean_val:
                    return item
            allowed = sorted(item.value for item in cls)
            raise ValueError(
                f"Unsupported struct_source '{value}'. Allowed: {allowed}"
            )
        raise ValueError(f"Invalid struct_source type: {type(value)}")


@dataclass
class BRCDMRISessionInput:
    """Resolved BRC diffusion inputs and metadata for one subject or session.

    Parameters
    ------------
    session_label: Optional[str]
        Optional BIDS session folder name (e.g. 'ses-01'), or None.
    subject_output_dir: str
        Output directory root for this subject or session.
    input_images: str
        At-separated primary phase-encoding NIfTI image paths.
    input_images_2: str
        At-separated reverse phase-encoding NIfTI paths, or 'NONE'.
    apply_topup: str
        BRC apply-topup flag ('yes' or 'no').
    pe_dir: int
        BRC phase encoding axis code (1 for LR/RL, 2 for AP/PA).
    echospacing: float
        Effective echo spacing in seconds.
    slspec: str
        Path to BIDS JSON sidecar for slice timing, or 'NONE'.
    """

    session_label: Optional[str]
    subject_output_dir: str
    input_images: str
    input_images_2: str
    apply_topup: str
    pe_dir: int
    echospacing: float
    slspec: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize session input metadata to a JSON-compatible dictionary.

        Returns
        --------
            Dict[str, Any]: dictionary object
                Dictionary representation of this session input.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "BRCDMRISessionInput":
        """Deserialize a BRCDMRISessionInput instance from a dictionary.

        Parameters
        ------------
        payload: Dict[str, Any]
            Dictionary containing serialized session input fields.

        Returns
        --------
            BRCDMRISessionInput: BRCDMRISessionInput object
                Reconstructed session input instance.
        """
        return cls(
            session_label=payload.get("session_label"),
            subject_output_dir=str(payload["subject_output_dir"]),
            input_images=str(payload["input_images"]),
            input_images_2=str(payload["input_images_2"]),
            apply_topup=str(payload["apply_topup"]),
            pe_dir=int(payload["pe_dir"]),
            echospacing=float(payload["echospacing"]),
            slspec=str(payload["slspec"]),
        )


class BRCDMRIConfig:
    """Configuration container and validator for BRC dMRI preprocessing."""

    DEFAULT_B0DIST: ClassVar[int] = 150
    DEFAULT_B0MAXBVAL: ClassVar[int] = 50
    DEFAULT_DTIMAXSHELL: ClassVar[int] = 1500
    DEFAULT_PI_FACTOR: ClassVar[int] = 1

    def __init__(
        self,
        threads: int = 2,
        echospacing: Optional[float] = None,
        pe_dir: Optional[Any] = None,
        p_im: int = 1,
        cm_flag: Any = BRCDMRICombineMatchedFlag.ALL_UNCOMBINED,
        b0dist: int = 150,
        b0maxbval: int = 50,
        dtimaxshell: int = 1500,
        mppca: bool = False,
        unring: bool = False,
        qc: bool = True,
        slice2vol: bool = False,
        movebysusceptibility: bool = False,
        hires: bool = False,
        use_topup: str = "",
        reg: bool = False,
        struct_source: Any = BRCDMRIStructSource.FASTSURFER,
        synthseg_fast: bool = True,
        reg_dof: int = 6,
        tmp_dir: str = ".tmp",
        brc_dir: Optional[str] = None,
    ) -> None:
        """Initialize BRCDMRIConfig instance.

        Parameters
        ------------
        threads: int
            Maximum CPU thread count. Defaults to 2.
        echospacing: Optional[float]
            Optional echo spacing override in seconds. Defaults to None.
        pe_dir: Optional[Any]
            Optional phase encoding axis override (1 or 2). Defaults to None.
        p_im: int
            In-plane parallel imaging factor. Defaults to 1.
        cm_flag: Any
            CombineMatchedFlag enum or integer (0, 1, or 2). Defaults to 2.
        b0dist: int
            Minimum volume spacing between extracted b0s. Defaults to 150.
        b0maxbval: int
            Maximum b-value considered a b0 volume. Defaults to 50.
        dtimaxshell: int
            Maximum b-value shell used for DTI fitting. Defaults to 1500.
        mppca: bool
            Enable MP-PCA denoising. Defaults to False.
        unring: bool
            Enable Gibbs ringing removal via mrdegibbs. Defaults to False.
        qc: bool
            Enable eddy_quad quality control. Defaults to True.
        slice2vol: bool
            Enable slice-to-volume motion correction in eddy. Defaults to False.
        movebysusceptibility: bool
            Enable move-by-susceptibility estimation in eddy. Defaults to False.
        hires: bool
            Enable high-resolution BET threshold settings. Defaults to False.
        use_topup: str
            Optional path to precomputed topup directory. Defaults to "".
        reg: bool
            Enable BRC Part 4 diffusion-to-T1/MNI registration. Defaults to False.
        struct_source: Any
            Structural bridge segmentation source ('fastsurfer' or 'synthseg').
            Defaults to FASTSURFER.
        synthseg_fast: bool
            Pass --fast to mri_synthseg when using SynthSeg. Defaults to True.
        reg_dof: int
            Degrees of freedom for diffusion-to-T1 FLIRT/BBR registration.
            Defaults to 6.
        tmp_dir: str
            Path to project-local temporary directory. Defaults to ".tmp".
        brc_dir: Optional[str]
            Optional path to BRC_pipeline installation root. Defaults to None.

        Returns
        --------
            None: NoneType
                None return value.
        """
        self._threads = int(threads)
        self._echospacing = (
            float(echospacing) if echospacing is not None else None
        )
        self._pe_dir = (
            BRCDMRIPhaseEncodingAxis.from_value(pe_dir)
            if pe_dir is not None
            else None
        )
        self._p_im = int(p_im)
        self._cm_flag = BRCDMRICombineMatchedFlag.from_value(cm_flag)
        self._b0dist = int(b0dist)
        self._b0maxbval = int(b0maxbval)
        self._dtimaxshell = int(dtimaxshell)
        self._mppca = bool(mppca)
        self._unring = bool(unring)
        self._qc = bool(qc)
        self._slice2vol = bool(slice2vol)
        self._movebysusceptibility = bool(movebysusceptibility)
        self._hires = bool(hires)
        self._use_topup = str(use_topup).strip()
        self._reg = bool(reg)
        self._struct_source = BRCDMRIStructSource.from_value(struct_source)
        self._synthseg_fast = bool(synthseg_fast)
        self._reg_dof = int(reg_dof)
        self._tmp_dir = str(tmp_dir)
        self._brc_dir = str(brc_dir).strip() if brc_dir else None

    @property
    def threads(self) -> int:
        """Return configured CPU thread count.

        Returns
        --------
            int: integer object
                Configured number of threads.
        """
        return self._threads

    @property
    def echospacing(self) -> Optional[float]:
        """Return optional echo spacing override in seconds.

        Returns
        --------
            Optional[float]: float or None
                Echo spacing in seconds if explicitly configured.
        """
        return self._echospacing

    @property
    def pe_dir(self) -> Optional[BRCDMRIPhaseEncodingAxis]:
        """Return optional phase encoding axis override.

        Returns
        --------
            Optional[BRCDMRIPhaseEncodingAxis]: enum or None
                Phase encoding axis override if configured.
        """
        return self._pe_dir

    @property
    def p_im(self) -> int:
        """Return in-plane parallel imaging factor.

        Returns
        --------
            int: integer object
                Parallel imaging acceleration factor.
        """
        return self._p_im

    @property
    def cm_flag(self) -> BRCDMRICombineMatchedFlag:
        """Return CombineMatchedFlag setting.

        Returns
        --------
            BRCDMRICombineMatchedFlag: enum member
                CombineMatchedFlag enum setting.
        """
        return self._cm_flag

    @property
    def b0dist(self) -> int:
        """Return minimum volume spacing between extracted b0 images.

        Returns
        --------
            int: integer object
                Minimum spacing in volumes between b0 images.
        """
        return self._b0dist

    @property
    def b0maxbval(self) -> int:
        """Return maximum b-value threshold for b0 classification.

        Returns
        --------
            int: integer object
                Maximum b-value treated as b0.
        """
        return self._b0maxbval

    @property
    def dtimaxshell(self) -> int:
        """Return maximum b-value shell for DTI fitting.

        Returns
        --------
            int: integer object
                Maximum shell b-value included in dtifit.
        """
        return self._dtimaxshell

    @property
    def mppca(self) -> bool:
        """Return whether MP-PCA denoising is enabled.

        Returns
        --------
            bool: boolean object
                True if MP-PCA denoising is enabled.
        """
        return self._mppca

    @property
    def unring(self) -> bool:
        """Return whether Gibbs unringing is enabled.

        Returns
        --------
            bool: boolean object
                True if Gibbs unringing is enabled.
        """
        return self._unring

    @property
    def qc(self) -> bool:
        """Return whether eddy_quad QC is enabled.

        Returns
        --------
            bool: boolean object
                True if eddy_quad quality control is enabled.
        """
        return self._qc

    @property
    def slice2vol(self) -> bool:
        """Return whether slice-to-volume motion correction is enabled.

        Returns
        --------
            bool: boolean object
                True if slice-to-volume correction is enabled.
        """
        return self._slice2vol

    @property
    def movebysusceptibility(self) -> bool:
        """Return whether move-by-susceptibility estimation is enabled.

        Returns
        --------
            bool: boolean object
                True if move-by-susceptibility estimation is enabled.
        """
        return self._movebysusceptibility

    @property
    def hires(self) -> bool:
        """Return whether high-resolution processing mode is enabled.

        Returns
        --------
            bool: boolean object
                True if high-resolution mode is enabled.
        """
        return self._hires

    @property
    def use_topup(self) -> str:
        """Return optional precomputed topup directory path.

        Returns
        --------
            str: string object
                Path to existing topup folder or empty string.
        """
        return self._use_topup

    @property
    def reg(self) -> bool:
        """Return whether BRC Part 4 registration is enabled.

        Returns
        --------
            bool: boolean object
                True if diffusion-to-T1/MNI registration is enabled.
        """
        return self._reg

    @property
    def struct_source(self) -> BRCDMRIStructSource:
        """Return configured structural segmentation source enum.

        Returns
        --------
            BRCDMRIStructSource: enum member
                Configured structural bridge source ('fastsurfer'/'synthseg').
        """
        return self._struct_source

    @property
    def synthseg_fast(self) -> bool:
        """Return whether --fast flag is passed to mri_synthseg.

        Returns
        --------
            bool: boolean object
                True if SynthSeg fast mode is enabled.
        """
        return self._synthseg_fast

    @property
    def reg_dof(self) -> int:
        """Return degrees of freedom for diffusion-to-T1 registration.

        Returns
        --------
            int: integer object
                Registration degrees of freedom (6, 7, 9, or 12).
        """
        return self._reg_dof

    @property
    def tmp_dir(self) -> str:
        """Return temporary directory path.

        Returns
        --------
            str: string object
                Temporary directory path string.
        """
        return self._tmp_dir

    @property
    def brc_dir(self) -> Optional[str]:
        """Return optional BRC_pipeline installation root directory.

        Returns
        --------
            Optional[str]: string or None
                Configured BRC pipeline root directory.
        """
        return self._brc_dir

    def validate(self) -> bool:
        """Validate BRC dMRI configuration constraints.

        Returns
        --------
            bool: boolean object
                True if configuration parameters are valid.
        """
        if self._threads < 1:
            raise ValueError(
                f"Invalid thread count: {self._threads}. Must be >= 1."
            )
        if self._echospacing is not None and self._echospacing <= 0.0:
            raise ValueError(
                f"Invalid echospacing: {self._echospacing}. Must be > 0.0."
            )
        if self._p_im < 1:
            raise ValueError(
                f"Invalid p_im factor: {self._p_im}. Must be >= 1."
            )
        if self._b0dist < 1:
            raise ValueError(
                f"Invalid b0dist: {self._b0dist}. Must be >= 1."
            )
        if self._b0maxbval < 0:
            raise ValueError(
                f"Invalid b0maxbval: {self._b0maxbval}. Must be >= 0."
            )
        if self._dtimaxshell <= 0:
            raise ValueError(
                f"Invalid dtimaxshell: {self._dtimaxshell}. Must be > 0."
            )
        if self._reg_dof not in (6, 7, 9, 12):
            raise ValueError(
                f"Invalid reg_dof: {self._reg_dof}. Allowed: [6, 7, 9, 12]."
            )
        return True


class BRCDMRIPathResolver:
    """Path resolver for BRC diffusion derivatives and stage markers."""

    def __init__(self, derivatives_dir: str = "derivatives") -> None:
        """Initialize resolver with root derivatives directory.

        Parameters
        ------------
        derivatives_dir: str
            Path to root derivatives directory. Defaults to "derivatives".

        Returns
        --------
            None: NoneType
                None return value.
        """
        self._derivatives_dir = Path(derivatives_dir)

    @property
    def derivatives_dir(self) -> Path:
        """Return root derivatives directory path.

        Returns
        --------
            Path: Path object
                Root derivatives directory path.
        """
        return self._derivatives_dir

    @property
    def brc_dmri_dir(self) -> Path:
        """Return BRC dMRI derivatives directory path.

        Returns
        --------
            Path: Path object
                BRC dMRI derivatives root directory.
        """
        return self._derivatives_dir / "brc_dmri"

    def get_subject_dir(self, subject: str) -> Path:
        """Return subject output directory path under brc_dmri derivatives.

        Parameters
        ------------
        subject: str
            Subject identifier string (with or without 'sub-' prefix).

        Returns
        --------
            Path: Path object
                Subject derivatives directory path.
        """
        clean_sub = subject.replace("sub-", "").strip()
        return self.brc_dmri_dir / f"sub-{clean_sub}"

    def get_session_dir(
        self, subject: str, session_label: Optional[str] = None
    ) -> Path:
        """Return output root for a subject or specific session.

        Parameters
        ------------
        subject: str
            Subject identifier string.
        session_label: Optional[str]
            Optional session directory name (e.g. 'ses-01'). Defaults to None.

        Returns
        --------
            Path: Path object
                Output root directory for BRC dMRI layout.
        """
        subject_dir = self.get_subject_dir(subject)
        if session_label:
            return subject_dir / session_label
        return subject_dir

    def get_manifest_path(self, subject: str) -> Path:
        """Return path to subject BRC dMRI manifest JSON file.

        Parameters
        ------------
        subject: str
            Subject identifier string.

        Returns
        --------
            Path: Path object
                Manifest JSON file path.
        """
        return self.get_subject_dir(subject) / ".brc_dmri_manifest.json"

    def get_stage_marker(self, subject: str, stage: BRCDMRIStage) -> Path:
        """Return completion marker path for a specific pipeline stage.

        Parameters
        ------------
        subject: str
            Subject identifier string.
        stage: BRCDMRIStage
            Pipeline stage enum member.

        Returns
        --------
            Path: Path object
                Stage completion marker path.
        """
        subject_dir = self.get_subject_dir(subject)
        if stage == BRCDMRIStage.PART1:
            return subject_dir / ".brc_dmri_part1_complete"
        if stage == BRCDMRIStage.PART2:
            return subject_dir / ".brc_dmri_part2_complete"
        if stage == BRCDMRIStage.STRUCT_BRIDGE:
            return subject_dir / ".brc_dmri_struct_bridge_complete"
        if stage == BRCDMRIStage.PART4:
            return subject_dir / ".brc_dmri_reg_complete"
        return subject_dir / ".brc_dmri_complete"

    def get_subject_html_report(self, subject: str) -> Path:
        """Return summary HTML report path for a subject.

        Parameters
        ------------
        subject: str
            Subject identifier string.

        Returns
        --------
            Path: Path object
                Subject HTML summary report path.
        """
        clean_sub = subject.replace("sub-", "").strip()
        return self.brc_dmri_dir / f"sub-{clean_sub}.html"

    def get_brc_layout(self, output_root: Path) -> Dict[str, Path]:
        """Return dictionary of BRC internal directories for a run root.

        Parameters
        ------------
        output_root: Path
            Subject or session BRC output root directory.

        Returns
        --------
            Dict[str, Path]: dictionary object
                Mapping of BRC directory keys to Path objects.
        """
        analysis_dir = output_root / "analysis"
        dmri_dir = analysis_dir / "dMRI"
        preproc_dir = dmri_dir / "preproc"
        processed_dir = dmri_dir / "processed"
        log_dir = dmri_dir / "log"
        layout: Dict[str, Path] = {
            "raw_dmri": output_root / "raw" / "dMRI",
            "dmri_dir": dmri_dir,
            "log_dir": log_dir,
            "log_file": log_dir / "log.txt",
            "preproc_dir": preproc_dir,
            "processed_dir": processed_dir,
            "topup_dir": preproc_dir / "topup",
            "eddy_dir": preproc_dir / "eddy",
            "qc_dir": preproc_dir / "qc",
            "reg_dir": preproc_dir / "reg",
            "tbss_dir": preproc_dir / "tbss",
            "data_dir": processed_dir / "data",
            "data2str_dir": processed_dir / "data2str",
            "data2std_dir": processed_dir / "data2std",
        }
        return layout

    def get_brc_anat_layout(self, output_root: Path) -> Dict[str, Path]:
        """Return dictionary of BRC anatMRI/T1 paths expected by diff_reg.sh.

        Parameters
        ------------
        output_root: Path
            Subject or session BRC output root directory.

        Returns
        --------
            Dict[str, Path]: dictionary object
                Mapping of BRC structural directory and file keys to Paths.
        """
        t1_dir = output_root / "analysis" / "anatMRI" / "T1"
        preproc_t1 = t1_dir / "preproc"
        processed_t1 = t1_dir / "processed"
        data_t1 = processed_t1 / "data"
        seg_t1 = processed_t1 / "seg"
        tissue_t1 = seg_t1 / "tissue"
        sin_chan = tissue_t1 / "sing_chan"
        mult_chan = tissue_t1 / "multi_chan"
        reg_t1 = preproc_t1 / "reg"
        anat_layout: Dict[str, Path] = {
            "anat_root": output_root / "analysis" / "anatMRI",
            "t1_dir": t1_dir,
            "data_t1_dir": data_t1,
            "seg_t1_dir": seg_t1,
            "sin_chan_dir": sin_chan,
            "mult_chan_dir": mult_chan,
            "reg_t1_dir": reg_t1,
            "t1": data_t1 / "T1.nii.gz",
            "t1_unbiased": data_t1 / "T1_unbiased.nii.gz",
            "t1_unbiased_brain": data_t1 / "T1_unbiased_brain.nii.gz",
            "t1_brain_mask": data_t1 / "T1_brain_mask.nii.gz",
            "t1_wm_mask": sin_chan / "T1_WM_mask.nii.gz",
            "t1_parc": seg_t1 / "T1_parcellation.nii.gz",
            "t1_to_std_mat": reg_t1 / "T1_2_std.mat",
            "std_to_t1_mat": reg_t1 / "std_2_T1.mat",
            "t1_to_std_warp_field": reg_t1 / "T1_2_std_warp_field.nii.gz",
            "t1_to_std_warp_coeff": reg_t1 / "T1_2_std_warp_coeff.nii.gz",
            "t1_to_std_warp_jac": reg_t1 / "T1_2_std_warp_jac.nii.gz",
            "t1_to_std_warped": data_t1 / "T1_2_std_warped.nii.gz",
        }
        return anat_layout


class BRCDMRIInputDiscoverer:
    """Discovers BIDS DWI inputs and extracts BRC acquisition parameters."""

    def __init__(self, config: Optional[BRCDMRIConfig] = None) -> None:
        """Initialize input discoverer with BRC dMRI configuration.

        Parameters
        ------------
        config: Optional[BRCDMRIConfig]
            Optional configuration providing overrides. Defaults to None.

        Returns
        --------
            None: NoneType
                None return value.
        """
        self._config = config if config is not None else BRCDMRIConfig()
        self._logger = logging.getLogger(self.__class__.__name__)

    def _strip_nifti_suffix(self, nifti_path: Path) -> Path:
        """Strip .nii.gz or .nii extension from a NIfTI file path.

        Parameters
        ------------
        nifti_path: Path
            Path to NIfTI file.

        Returns
        --------
            Path: Path object
                Path without NIfTI extension.
        """
        name = nifti_path.name
        if name.endswith(".nii.gz"):
            return nifti_path.with_name(name[:-7])
        if name.endswith(".nii"):
            return nifti_path.with_name(name[:-4])
        return nifti_path

    def _read_json_sidecar(self, nifti_path: Path) -> Dict[str, Any]:
        """Read JSON sidecar associated with a NIfTI image if present.

        Parameters
        ------------
        nifti_path: Path
            Path to NIfTI image.

        Returns
        --------
            Dict[str, Any]: dictionary object
                Parsed JSON metadata dictionary, or empty dictionary.
        """
        stem_path = self._strip_nifti_suffix(nifti_path)
        json_path = stem_path.with_suffix(".json")
        if not json_path.is_file():
            return {}
        try:
            content = json_path.read_text(encoding="utf-8")
            parsed: Dict[str, Any] = json.loads(content)
            return parsed
        except (OSError, json.JSONDecodeError) as exc:
            self._logger.warning(
                "Could not parse JSON sidecar %s: %s", json_path, str(exc)
            )
            return {}

    def _extract_pe_code(
        self, nifti_path: Path, metadata: Dict[str, Any]
    ) -> Optional[str]:
        """Extract canonical phase encoding direction code (i, i-, j, j-).

        Parameters
        ------------
        nifti_path: Path
            Path to NIfTI file.
        metadata: Dict[str, Any]
            Parsed BIDS JSON sidecar dictionary.

        Returns
        --------
            Optional[str]: string or None
                Canonical PE direction code ('i', 'i-', 'j', 'j-') or None.
        """
        raw_ped = str(metadata.get("PhaseEncodingDirection", "")).strip()
        if raw_ped.lower() in ("i", "i-", "j", "j-"):
            return raw_ped.lower()

        lower_name = nifti_path.name.lower()
        if "_dir-ap_" in lower_name:
            return "j-"
        if "_dir-pa_" in lower_name:
            return "j"
        if "_dir-rl_" in lower_name:
            return "i-"
        if "_dir-lr_" in lower_name:
            return "i"
        return None

    def _axis_from_pe_code(
        self, pe_code: Optional[str]
    ) -> BRCDMRIPhaseEncodingAxis:
        """Map a canonical phase encoding direction code to BRC axis enum.

        Parameters
        ------------
        pe_code: Optional[str]
            Phase encoding code ('i', 'i-', 'j', 'j-') or None.

        Returns
        --------
            BRCDMRIPhaseEncodingAxis: enum member
                Resolved BRC phase encoding axis enum.
        """
        if self._config.pe_dir is not None:
            return self._config.pe_dir
        if pe_code in ("i", "i-"):
            return BRCDMRIPhaseEncodingAxis.LR_RL
        return BRCDMRIPhaseEncodingAxis.AP_PA

    def _opposite_pe_code(self, pe_code: Optional[str]) -> Optional[str]:
        """Return the opposing phase encoding direction code.

        Parameters
        ------------
        pe_code: Optional[str]
            Canonical PE code ('i', 'i-', 'j', 'j-') or None.

        Returns
        --------
            Optional[str]: string or None
                Opposite PE code, or None if input is None.
        """
        opposites: Dict[str, str] = {
            "i": "i-",
            "i-": "i",
            "j": "j-",
            "j-": "j",
        }
        if pe_code is None:
            return None
        return opposites.get(pe_code)

    def _get_image_shape(self, nifti_path: Path) -> Tuple[int, ...]:
        """Read voxel array dimensions from a NIfTI image header.

        Parameters
        ------------
        nifti_path: Path
            Path to NIfTI image file.

        Returns
        --------
            Tuple[int, ...]: tuple of integers
                NIfTI image header shape tuple.
        """
        import nibabel as nib

        img = nib.load(str(nifti_path))
        shape_tuple: Tuple[int, ...] = tuple(int(dim) for dim in img.shape)
        return shape_tuple

    def _resolve_echospacing(
        self,
        nifti_path: Path,
        metadata: Dict[str, Any],
        pe_axis: BRCDMRIPhaseEncodingAxis,
    ) -> float:
        """Resolve echo spacing in seconds from config or BIDS JSON metadata.

        Parameters
        ------------
        nifti_path: Path
            Path to primary DWI NIfTI image.
        metadata: Dict[str, Any]
            Parsed JSON sidecar dictionary.
        pe_axis: BRCDMRIPhaseEncodingAxis
            Phase encoding axis enum.

        Returns
        --------
            float: floating point number
                Effective echo spacing in seconds.
        """
        if self._config.echospacing is not None:
            return self._config.echospacing

        eff_es = metadata.get("EffectiveEchoSpacing")
        if eff_es is not None:
            return float(eff_es)

        total_ro = metadata.get("TotalReadoutTime")
        if total_ro is not None:
            shape = self._get_image_shape(nifti_path)
            dim_index = 0 if pe_axis == BRCDMRIPhaseEncodingAxis.LR_RL else 1
            dim_p = shape[dim_index]
            if dim_p > 1:
                derived_es = float(total_ro) / float(dim_p - 1)
                return derived_es

        raise ValueError(
            f"Could not determine echospacing for {nifti_path}. "
            "Provide EffectiveEchoSpacing/TotalReadoutTime in BIDS JSON "
            "or set brc_dmri.echospacing in config."
        )

    def _find_valid_dwi_scans(self, dwi_dir: Path) -> List[Path]:
        """Find DWI NIfTI images in a directory that have bval/bvec sidecars.

        Parameters
        ------------
        dwi_dir: Path
            Path to a BIDS dwi/ modality directory.

        Returns
        --------
            List[Path]: list of Path objects
                Sorted list of valid DWI NIfTI file paths.
        """
        candidates: List[Path] = sorted(dwi_dir.glob("*_dwi.nii.gz")) + sorted(
            dwi_dir.glob("*_dwi.nii")
        )
        valid_scans: List[Path] = []
        for scan_path in candidates:
            stem_path = self._strip_nifti_suffix(scan_path)
            bval_path = stem_path.with_suffix(".bval")
            bvec_path = stem_path.with_suffix(".bvec")
            if bval_path.is_file() and bvec_path.is_file():
                valid_scans.append(scan_path)
            else:
                self._logger.warning(
                    "Skipping DWI %s without matching .bval/.bvec", scan_path
                )
        return valid_scans

    def _stage_fmap_as_dwi(
        self, fmap_path: Path, staging_dir: Path
    ) -> Path:
        """Stage a reverse-PE fmap EPI, preserving real bval/bvec if present.

        Parameters
        ------------
        fmap_path: Path
            Path to BIDS fmap EPI NIfTI file.
        staging_dir: Path
            Directory in which to write staged NIfTI copy and bval/bvec.

        Returns
        --------
            Path: Path object
                Path to the fmap NIfTI (direct if bval/bvec exist, else staged).
        """
        src_stem = self._strip_nifti_suffix(fmap_path)
        src_bval = src_stem.with_suffix(".bval")
        src_bvec = src_stem.with_suffix(".bvec")
        if src_bval.is_file() and src_bvec.is_file():
            return fmap_path

        staging_dir.mkdir(parents=True, exist_ok=True)
        staged_nifti = staging_dir / fmap_path.name
        shutil.copy2(fmap_path, staged_nifti)

        shape = self._get_image_shape(fmap_path)
        num_vols = shape[3] if len(shape) >= 4 else 1

        stem_path = self._strip_nifti_suffix(staged_nifti)
        zeros_row = " ".join(["0"] * num_vols)
        stem_path.with_suffix(".bval").write_text(
            f"{zeros_row}\n", encoding="utf-8"
        )
        stem_path.with_suffix(".bvec").write_text(
            f"{zeros_row}\n{zeros_row}\n{zeros_row}\n", encoding="utf-8"
        )
        return staged_nifti

    def _find_reverse_fmap(
        self,
        session_root: Path,
        primary_scans: List[Path],
        opposite_pe: Optional[str],
    ) -> Optional[Path]:
        """Locate a reverse-PE spin-echo EPI fieldmap matching DWI scans.

        Parameters
        ------------
        session_root: Path
            BIDS subject or session directory containing dwi/ and fmap/.
        primary_scans: List[Path]
            List of primary DWI NIfTI paths.
        opposite_pe: Optional[str]
            Expected opposite PE direction code ('i', 'i-', 'j', 'j-').

        Returns
        --------
            Optional[Path]: Path object or None
                Matching reverse-PE fieldmap NIfTI path, or None.
        """
        fmap_dir = session_root / "fmap"
        if not fmap_dir.is_dir() or opposite_pe is None:
            return None

        epi_candidates = sorted(fmap_dir.glob("*_epi.nii.gz")) + sorted(
            fmap_dir.glob("*_epi.nii")
        )
        primary_names = {scan.name for scan in primary_scans}
        fallback_match: Optional[Path] = None

        for epi_path in epi_candidates:
            epi_meta = self._read_json_sidecar(epi_path)
            epi_pe = self._extract_pe_code(epi_path, epi_meta)
            if epi_pe != opposite_pe:
                continue

            intended_for = epi_meta.get("IntendedFor", [])
            if isinstance(intended_for, str):
                intended_for = [intended_for]
            matches_intended = any(
                any(pname in str(entry) for pname in primary_names)
                for entry in intended_for
            )
            if matches_intended or "acq-dwi" in epi_path.name.lower():
                return epi_path
            if (
                fallback_match is None
                and "acq-bold" not in epi_path.name.lower()
            ):
                fallback_match = epi_path

        return fallback_match

    def _pad_input_pairs(
        self, pos_paths: List[Path], neg_paths: List[Path]
    ) -> Tuple[str, str]:
        """Format Pos/Neg image lists as equal-length '@'-joined strings.

        Parameters
        ------------
        pos_paths: List[Path]
            Primary phase encoding NIfTI paths.
        neg_paths: List[Path]
            Reverse phase encoding NIfTI paths.

        Returns
        --------
            Tuple[str, str]: tuple of two strings
                Formatted (input_images, input_images_2) strings for BRC.
        """
        if not neg_paths:
            return ("@".join(str(p) for p in pos_paths), "NONE")

        max_len = max(len(pos_paths), len(neg_paths))
        pos_entries = [str(p) for p in pos_paths] + ["EMPTY"] * (
            max_len - len(pos_paths)
        )
        neg_entries = [str(p) for p in neg_paths] + ["EMPTY"] * (
            max_len - len(neg_paths)
        )
        return ("@".join(pos_entries), "@".join(neg_entries))

    def _discover_single_session(
        self,
        session_root: Path,
        session_label: Optional[str],
        output_root: Path,
        work_dir: Path,
    ) -> BRCDMRISessionInput:
        """Discover BRC inputs for a single BIDS subject or session root.

        Parameters
        ------------
        session_root: Path
            BIDS subject or session directory containing dwi/.
        session_label: Optional[str]
            Session folder name (e.g. 'ses-01') or None.
        output_root: Path
            BRC output root directory for this subject or session.
        work_dir: Path
            Working directory for staging synthetic fmap sidecars if needed.

        Returns
        --------
            BRCDMRISessionInput: BRCDMRISessionInput object
                Resolved BRC inputs and metadata for the session.
        """
        dwi_dir = session_root / "dwi"
        valid_scans = self._find_valid_dwi_scans(dwi_dir)
        if not valid_scans:
            raise FileNotFoundError(
                f"No valid DWI scans with .bval/.bvec found in {dwi_dir}"
            )

        grouped: Dict[str, List[Path]] = {}
        first_meta_by_scan: Dict[Path, Dict[str, Any]] = {}
        for scan_path in valid_scans:
            meta = self._read_json_sidecar(scan_path)
            first_meta_by_scan[scan_path] = meta
            pe_code = self._extract_pe_code(scan_path, meta) or "unknown"
            grouped.setdefault(pe_code, []).append(scan_path)

        primary_pe: Optional[str] = None
        pos_scans: List[Path] = []
        neg_scans: List[Path] = []

        if "j-" in grouped and "j" in grouped:
            primary_pe = "j-"
            pos_scans = grouped["j-"]
            neg_scans = grouped["j"]
        elif "i-" in grouped and "i" in grouped:
            primary_pe = "i-"
            pos_scans = grouped["i-"]
            neg_scans = grouped["i"]
        else:
            primary_pe = next(iter(grouped.keys()))
            pos_scans = valid_scans
            if primary_pe == "unknown":
                primary_pe = None

        if not neg_scans and primary_pe is not None:
            opp_pe = self._opposite_pe_code(primary_pe)
            reverse_fmap = self._find_reverse_fmap(
                session_root=session_root,
                primary_scans=pos_scans,
                opposite_pe=opp_pe,
            )
            if reverse_fmap is not None:
                stage_subdir = work_dir / "staged_fmap" / (
                    session_label or "single"
                )
                staged_fmap = self._stage_fmap_as_dwi(
                    fmap_path=reverse_fmap, staging_dir=stage_subdir
                )
                neg_scans = [staged_fmap]

        primary_scan = pos_scans[0]
        primary_meta = first_meta_by_scan[primary_scan]
        pe_axis = self._axis_from_pe_code(primary_pe)
        echospacing = self._resolve_echospacing(
            nifti_path=primary_scan, metadata=primary_meta, pe_axis=pe_axis
        )

        input_1, input_2 = self._pad_input_pairs(pos_scans, neg_scans)
        apply_topup = "yes" if input_2 != "NONE" else "no"

        slspec = "NONE"
        primary_json = self._strip_nifti_suffix(primary_scan).with_suffix(
            ".json"
        )
        if primary_json.is_file() and "SliceTiming" in primary_meta:
            slspec = str(primary_json)

        session_input = BRCDMRISessionInput(
            session_label=session_label,
            subject_output_dir=str(output_root.resolve()),
            input_images=input_1,
            input_images_2=input_2,
            apply_topup=apply_topup,
            pe_dir=pe_axis.value,
            echospacing=echospacing,
            slspec=slspec,
        )
        return session_input

    def discover_subject_sessions(
        self,
        bids_dir: Path,
        output_dir: Path,
        subject: str,
        work_dir: Path,
    ) -> List[BRCDMRISessionInput]:
        """Discover all BIDS DWI sessions for a subject.

        Parameters
        ------------
        bids_dir: Path
            BIDS dataset root directory.
        output_dir: Path
            BRC dMRI derivatives root directory.
        subject: str
            Subject identifier string (with or without 'sub-' prefix).
        work_dir: Path
            Working directory for staged auxiliary inputs.

        Returns
        --------
            List[BRCDMRISessionInput]: list of BRCDMRISessionInput objects
                Discovered session input records for the subject.
        """
        clean_sub = subject.replace("sub-", "").strip()
        sub_bids_dir = bids_dir / f"sub-{clean_sub}"
        sub_out_dir = output_dir / f"sub-{clean_sub}"

        session_dirs = sorted(
            path
            for path in sub_bids_dir.glob("ses-*")
            if path.is_dir() and (path / "dwi").is_dir()
        )
        discovered: List[BRCDMRISessionInput] = []

        if session_dirs:
            for ses_dir in session_dirs:
                ses_label = ses_dir.name
                ses_input = self._discover_single_session(
                    session_root=ses_dir,
                    session_label=ses_label,
                    output_root=sub_out_dir / ses_label,
                    work_dir=work_dir,
                )
                discovered.append(ses_input)
        elif (sub_bids_dir / "dwi").is_dir():
            single_input = self._discover_single_session(
                session_root=sub_bids_dir,
                session_label=None,
                output_root=sub_out_dir,
                work_dir=work_dir,
            )
            discovered.append(single_input)
        else:
            raise FileNotFoundError(
                f"No dwi/ directory found for subject sub-{clean_sub} "
                f"in {sub_bids_dir}"
            )

        return discovered


class BRCDMRICommandBuilder:
    """Builder for BRC diffusion pipeline part 1, 2, and 3 CLI commands."""

    def __init__(self, config: Optional[BRCDMRIConfig] = None) -> None:
        """Initialize command builder with validated BRC dMRI configuration.

        Parameters
        ------------
        config: Optional[BRCDMRIConfig]
            Optional BRCDMRIConfig instance. Defaults to None.

        Returns
        --------
            None: NoneType
                None return value.
        """
        self._config = config if config is not None else BRCDMRIConfig()
        self._config.validate()

    @property
    def config(self) -> BRCDMRIConfig:
        """Return active BRCDMRIConfig instance.

        Returns
        --------
            BRCDMRIConfig: BRCDMRIConfig object
                Active configuration object.
        """
        return self._config

    def _bool_to_yes_no(self, flag: bool) -> str:
        """Convert a Python boolean into BRC 'yes' or 'no' string.

        Parameters
        ------------
        flag: bool
            Boolean flag value.

        Returns
        --------
            str: string object
                'yes' if True, else 'no'.
        """
        return "yes" if flag else "no"

    def resolve_scripts_dir(self, env: Optional[Dict[str, str]] = None) -> Path:
        """Resolve directory containing BRC dMRI_preproc_part_*.sh scripts.

        Parameters
        ------------
        env: Optional[Dict[str, str]]
            Environment dictionary to inspect. Defaults to os.environ.

        Returns
        --------
            Path: Path object
                Path to BRC_diffusion_pipeline/scripts directory.
        """
        active_env = env if env is not None else dict(os.environ)
        if self._config.brc_dir:
            brc_path = Path(self._config.brc_dir)
            if (brc_path / "dMRI_preproc_part_1.sh").is_file():
                return brc_path
            return brc_path / "BRC_diffusion_pipeline" / "scripts"

        brc_dmri_scr = active_env.get("BRC_DMRI_SCR", "").strip()
        if brc_dmri_scr:
            return Path(brc_dmri_scr)

        brc_dir = active_env.get("BRCDIR", "").strip()
        if brc_dir:
            return Path(brc_dir) / "BRC_diffusion_pipeline" / "scripts"

        raise EnvironmentError(
            "BRC diffusion scripts directory could not be resolved. "
            "Ensure brc-pipelines-img module is loaded (setting BRC_DMRI_SCR) "
            "or pass --brc-dir."
        )

    def build_part1_command(
        self,
        scripts_dir: Path,
        session_input: BRCDMRISessionInput,
        layout: Dict[str, Path],
    ) -> List[str]:
        """Build command token list for BRC dMRI_preproc_part_1.sh.

        Parameters
        ------------
        scripts_dir: Path
            Directory containing BRC diffusion scripts.
        session_input: BRCDMRISessionInput
            Resolved session input metadata.
        layout: Dict[str, Path]
            BRC internal directory mapping from BRCDMRIPathResolver.

        Returns
        --------
            List[str]: list of strings
                CLI command tokens for Part 1 execution.
        """
        script_path = scripts_dir / "dMRI_preproc_part_1.sh"
        command: List[str] = [
            "bash",
            str(script_path),
            f"--dmrirawfolder={layout['raw_dmri']}",
            f"--eddyfolder={layout['eddy_dir']}",
            f"--topupfolder={layout['topup_dir']}",
            f"--inputimage={session_input.input_images}",
            f"--inputimage2={session_input.input_images_2}",
            f"--pedirection={session_input.pe_dir}",
            f"--applytopup={session_input.apply_topup}",
            f"--echospacing={session_input.echospacing}",
            f"--b0dist={self._config.b0dist}",
            f"--b0maxbval={self._config.b0maxbval}",
            f"--pifactor={self._config.p_im}",
            f"--hires={self._bool_to_yes_no(self._config.hires)}",
            "--donoddi=no",
            "--dodki=no",
            "--dowmti=no",
            "--dofwdti=no",
            f"--domppca={self._bool_to_yes_no(self._config.mppca)}",
            f"--dounring={self._bool_to_yes_no(self._config.unring)}",
            f"--usetopuppath={self._config.use_topup}",
            f"--logfile={layout['log_file']}",
        ]
        return command

    def build_part2_command(
        self,
        scripts_dir: Path,
        session_input: BRCDMRISessionInput,
        layout: Dict[str, Path],
    ) -> List[str]:
        """Build command token list for BRC dMRI_preproc_part_2.sh.

        Parameters
        ------------
        scripts_dir: Path
            Directory containing BRC diffusion scripts.
        session_input: BRCDMRISessionInput
            Resolved session input metadata.
        layout: Dict[str, Path]
            BRC internal directory mapping from BRCDMRIPathResolver.

        Returns
        --------
            List[str]: list of strings
                CLI command tokens for Part 2 execution.
        """
        script_path = scripts_dir / "dMRI_preproc_part_2.sh"
        slspec_arg = (
            session_input.slspec if self._config.slice2vol else "NONE"
        )
        move_flag = self._bool_to_yes_no(self._config.movebysusceptibility)
        command: List[str] = [
            "bash",
            str(script_path),
            f"--eddyfolder={layout['eddy_dir']}",
            f"--topupfolder={layout['topup_dir']}",
            f"--applytopup={session_input.apply_topup}",
            f"--doqc={self._bool_to_yes_no(self._config.qc)}",
            f"--qcdir={layout['qc_dir']}",
            f"--slice2vol={self._bool_to_yes_no(self._config.slice2vol)}",
            f"--slspec={slspec_arg}",
            f"--movebysuscept={move_flag}",
            f"--hires={self._bool_to_yes_no(self._config.hires)}",
            "--skip_preproc=no",
            f"--logfile={layout['log_file']}",
        ]
        return command

    def build_part3_command(
        self,
        scripts_dir: Path,
        session_input: BRCDMRISessionInput,
        layout: Dict[str, Path],
    ) -> List[str]:
        """Build command token list for BRC dMRI_preproc_part_3.sh.

        Parameters
        ------------
        scripts_dir: Path
            Directory containing BRC diffusion scripts.
        session_input: BRCDMRISessionInput
            Resolved session input metadata.
        layout: Dict[str, Path]
            BRC internal directory mapping from BRCDMRIPathResolver.

        Returns
        --------
            List[str]: list of strings
                CLI command tokens for Part 3 execution.
        """
        script_path = scripts_dir / "dMRI_preproc_part_3.sh"
        command: List[str] = [
            "bash",
            str(script_path),
            f"--workingdir={layout['dmri_dir']}",
            f"--eddyfolder={layout['eddy_dir']}",
            f"--datafolder={layout['data_dir']}",
            f"--combinematched={self._config.cm_flag.value}",
            f"--applytopup={session_input.apply_topup}",
            f"--hires={self._bool_to_yes_no(self._config.hires)}",
            "--donoddi=no",
            "--dodki=no",
            "--dowmti=no",
            "--dofwdti=no",
            f"--b0maxbval={self._config.b0maxbval}",
            f"--dtimaxshell={self._config.dtimaxshell}",
            "--skip_preproc=no",
            f"--logfile={layout['log_file']}",
        ]
        return command

    def build_part4_command(
        self,
        scripts_dir: Path,
        session_input: BRCDMRISessionInput,
        layout: Dict[str, Path],
        anat_layout: Dict[str, Path],
        subject: str,
        start_time: int,
    ) -> List[str]:
        """Build command token list for BRC dMRI_preproc_part_4.sh (--reg).

        Parameters
        ------------
        scripts_dir: Path
            Directory containing BRC diffusion scripts.
        session_input: BRCDMRISessionInput
            Resolved session input metadata.
        layout: Dict[str, Path]
            BRC diffusion directory mapping.
        anat_layout: Dict[str, Path]
            BRC anatMRI/T1 directory mapping.
        subject: str
            Subject identifier string.
        start_time: int
            Unix timestamp in seconds for BRC runtime logging.

        Returns
        --------
            List[str]: list of strings
                CLI command tokens for Part 4 registration execution.
        """
        script_path = scripts_dir / "dMRI_preproc_part_4.sh"
        clean_sub = subject.replace("sub-", "").strip()
        data_t1 = anat_layout["data_t1_dir"]
        command: List[str] = [
            "bash",
            str(script_path),
            "--doreg=yes",
            f"--multchant1folder={anat_layout['mult_chan_dir']}",
            f"--sinchant1folder={anat_layout['sin_chan_dir']}",
            f"--datafolder={layout['data_dir']}",
            f"--regfolder={layout['reg_dir']}",
            f"--t1={data_t1 / 'T1'}",
            f"--t1restore={data_t1 / 'T1_unbiased'}",
            f"--t1brain={data_t1 / 'T1_unbiased_brain'}",
            f"--dof={self._config.reg_dof}",
            f"--datat1folder={data_t1}",
            f"--regt1folder={anat_layout['reg_t1_dir']}",
            f"--outstr={layout['data2str_dir']}",
            f"--outstd={layout['data2std_dir']}",
            "--dotbss=no",
            "--tbssregmethod=fnirt",
            f"--workingdir={layout['dmri_dir']}",
            f"--tbssfolder={layout['tbss_dir']}",
            "--donoddi=no",
            "--doalps=no",
            "--doautoptx=no",
            "--doxtract=no",
            f"--start={start_time}",
            f"--subject=sub-{clean_sub}",
            f"--slspec={session_input.slspec}",
            f"--logfile={layout['log_file']}",
        ]
        return command


class BRCDMRIStructuralBridge:
    """Populates BRC anatMRI/T1/ inputs using FastSurfer or SynthSeg + FSL."""

    CEREBRAL_WM_LABELS: ClassVar[Tuple[int, ...]] = (
        2,
        41,
        77,
        251,
        252,
        253,
        254,
        255,
    )

    def __init__(self) -> None:
        """Initialize BRCDMRIStructuralBridge with class logger.

        Returns
        --------
            None: NoneType
                None return value.
        """
        self._logger = logging.getLogger(self.__class__.__name__)

    def _ensure_anat_directories(
        self, anat_layout: Dict[str, Path]
    ) -> Path:
        """Create required BRC anatMRI/T1 directory scaffold.

        Parameters
        ------------
        anat_layout: Dict[str, Path]
            BRC structural path dictionary.

        Returns
        --------
            Path: Path object
                Path to created T1 root directory.
        """
        for key in (
            "data_t1_dir",
            "seg_t1_dir",
            "sin_chan_dir",
            "mult_chan_dir",
            "reg_t1_dir",
        ):
            anat_layout[key].mkdir(parents=True, exist_ok=True)
        return anat_layout["t1_dir"]

    def _run_tool(self, command: List[str], env: Dict[str, str]) -> int:
        """Run an external CLI command and log non-zero exit codes.

        Parameters
        ------------
        command: List[str]
            CLI command token list.
        env: Dict[str, str]
            Subprocess environment dictionary.

        Returns
        --------
            int: integer object
                Process return code.
        """
        self._logger.info("Executing bridge command: %s", " ".join(command))
        result = subprocess.run(command, env=env, check=False)
        if result.returncode != 0:
            self._logger.error(
                "Bridge command failed with exit code %d", result.returncode
            )
        return int(result.returncode)

    def _extract_t1_and_masks(
        self,
        t1_source_path: Path,
        seg_path: Path,
        anat_layout: Dict[str, Path],
        brain_mask_source: Optional[Path] = None,
    ) -> Path:
        """Write T1, T1_unbiased, T1_unbiased_brain, and T1_WM_mask NIfTIs.

        Parameters
        ------------
        t1_source_path: Path
            Source T1w volume aligned with seg_path (.mgz or .nii.gz).
        seg_path: Path
            FreeSurfer/FastSurfer/SynthSeg discrete segmentation volume.
        anat_layout: Dict[str, Path]
            Target BRC anatMRI/T1 file path mapping.
        brain_mask_source: Optional[Path]
            Optional explicit brain mask image; defaults to seg > 0.

        Returns
        --------
            Path: Path object
                Path to written T1_WM_mask.nii.gz.
        """
        import nibabel as nib
        import numpy as np

        t1_img = nib.load(str(t1_source_path))
        t1_data = np.asarray(t1_img.dataobj, dtype=np.float32)
        affine = t1_img.affine

        seg_img = nib.load(str(seg_path))
        seg_data = np.rint(np.asarray(seg_img.dataobj)).astype(np.int32)

        if brain_mask_source is not None and brain_mask_source.is_file():
            mask_img = nib.load(str(brain_mask_source))
            brain_mask = (np.asarray(mask_img.dataobj) > 0).astype(np.uint8)
        else:
            brain_mask = (seg_data > 0).astype(np.uint8)

        wm_mask = np.isin(seg_data, self.CEREBRAL_WM_LABELS).astype(np.uint8)
        brain_data = (t1_data * brain_mask.astype(np.float32)).astype(
            np.float32
        )

        nib.save(nib.Nifti1Image(t1_data, affine), str(anat_layout["t1"]))
        nib.save(
            nib.Nifti1Image(t1_data, affine), str(anat_layout["t1_unbiased"])
        )
        nib.save(
            nib.Nifti1Image(brain_data, affine),
            str(anat_layout["t1_unbiased_brain"]),
        )
        nib.save(
            nib.Nifti1Image(brain_mask, affine),
            str(anat_layout["t1_brain_mask"]),
        )
        nib.save(
            nib.Nifti1Image(wm_mask, affine), str(anat_layout["t1_wm_mask"])
        )
        nib.save(
            nib.Nifti1Image(seg_data, affine), str(anat_layout["t1_parc"])
        )
        return anat_layout["t1_wm_mask"]

    def _reorient_anat_volumes(
        self, anat_layout: Dict[str, Path], env: Dict[str, str]
    ) -> int:
        """Reorient extracted structural NIfTIs to FSL standard orientation.

        Parameters
        ------------
        anat_layout: Dict[str, Path]
            BRC structural file mapping.
        env: Dict[str, str]
            Subprocess environment containing FSLDIR.

        Returns
        --------
            int: integer object
                Zero on success, non-zero if fslreorient2std fails.
        """
        fsl_dir = env.get("FSLDIR", "").strip()
        reorient_bin = (
            str(Path(fsl_dir) / "bin" / "fslreorient2std")
            if fsl_dir
            else "fslreorient2std"
        )
        for key in (
            "t1",
            "t1_unbiased",
            "t1_unbiased_brain",
            "t1_brain_mask",
            "t1_wm_mask",
            "t1_parc",
        ):
            vol_path = str(anat_layout[key])
            rc = self._run_tool([reorient_bin, vol_path, vol_path], env=env)
            if rc != 0:
                return rc
        return 0

    def _resolve_fastsurfer_inputs(
        self, fastsurfer_subject_dir: Path
    ) -> Tuple[Path, Path, Optional[Path]]:
        """Locate bias-corrected T1, DKT parcellation, and mask in FastSurfer.

        Parameters
        ------------
        fastsurfer_subject_dir: Path
            FastSurfer subject output directory (e.g. fastsurfer/sub-01).

        Returns
        --------
            Tuple[Path, Path, Optional[Path]]: tuple of paths
                (t1_volume_path, seg_path, optional_mask_path).
        """
        mri_dir = fastsurfer_subject_dir / "mri"
        seg_candidates = [
            mri_dir / "aparc.DKTatlas+aseg.deep.withCC.mgz",
            mri_dir / "aparc.DKTatlas+aseg.deep.mgz",
            mri_dir / "aparc.DKTatlas+aseg.mgz",
            mri_dir / "aseg.auto_noCCseg.mgz",
        ]
        seg_path = next((p for p in seg_candidates if p.is_file()), None)
        if seg_path is None:
            raise FileNotFoundError(
                f"No FastSurfer segmentation found in {mri_dir}"
            )

        t1_candidates = [
            mri_dir / "orig_nu.mgz",
            mri_dir / "nu.mgz",
            mri_dir / "T1.mgz",
            mri_dir / "orig.mgz",
        ]
        t1_path = next((p for p in t1_candidates if p.is_file()), None)
        if t1_path is None:
            raise FileNotFoundError(
                f"No FastSurfer T1 volume found in {mri_dir}"
            )

        mask_candidate = mri_dir / "mask.mgz"
        mask_path = mask_candidate if mask_candidate.is_file() else None
        return (t1_path, seg_path, mask_path)

    def build_synthseg_command(
        self,
        t1w_path: Path,
        seg_output: Path,
        resample_output: Path,
        threads: int,
        synthseg_fast: bool,
    ) -> List[str]:
        """Build mri_synthseg CLI command with cortical parcellation.

        Parameters
        ------------
        t1w_path: Path
            Input BIDS T1w NIfTI path.
        seg_output: Path
            Output SynthSeg segmentation NIfTI path.
        resample_output: Path
            Output 1 mm resampled T1w NIfTI path aligned with segmentation.
        threads: int
            Number of CPU threads for TensorFlow.
        synthseg_fast: bool
            Whether to pass --fast for faster CPU inference.

        Returns
        --------
            List[str]: list of strings
                CLI command tokens for mri_synthseg.
        """
        command: List[str] = [
            "mri_synthseg",
            "--i",
            str(t1w_path),
            "--o",
            str(seg_output),
            "--resample",
            str(resample_output),
            "--parc",
            "--cpu",
            "--threads",
            str(threads),
        ]
        if synthseg_fast:
            command.append("--fast")
        return command

    def compute_mni_warps(
        self, anat_layout: Dict[str, Path], env: Dict[str, str]
    ) -> int:
        """Compute FSL FLIRT + FNIRT T1-to-MNI152 warps expected by diff_reg.

        Parameters
        ------------
        anat_layout: Dict[str, Path]
            BRC anatMRI/T1 path mapping containing T1.nii.gz.
        env: Dict[str, str]
            Subprocess environment containing FSLDIR and optional BRC_GLOBAL_DIR.

        Returns
        --------
            int: integer object
                Zero on success, non-zero if any FSL registration tool fails.
        """
        fsl_dir = Path(env.get("FSLDIR", "/usr/local/fsl"))
        flirt_bin = str(fsl_dir / "bin" / "flirt")
        convert_xfm_bin = str(fsl_dir / "bin" / "convert_xfm")
        fnirt_bin = str(fsl_dir / "bin" / "fnirt")
        mni_ref = str(fsl_dir / "data" / "standard" / "MNI152_T1_1mm")

        brc_global = env.get("BRC_GLOBAL_DIR", "").strip()
        fnirt_cnf = ""
        ref_mask = ""
        if brc_global:
            cnf_cand = Path(brc_global) / "config" / "bb_fnirt.cnf"
            mask_cand = (
                Path(brc_global)
                / "templates"
                / "MNI152_T1_1mm_brain_mask_dil_GD7.nii.gz"
            )
            if cnf_cand.is_file():
                fnirt_cnf = str(cnf_cand)
            if mask_cand.is_file():
                ref_mask = str(mask_cand)
        if not fnirt_cnf:
            fnirt_cnf = str(fsl_dir / "etc" / "flirtsch" / "T1_2_MNI152_2mm.cnf")
        if not ref_mask:
            ref_mask = str(
                fsl_dir / "data" / "standard" / "MNI152_T1_1mm_brain_mask_dil"
            )

        flirt_cmd = [
            flirt_bin,
            "-interp",
            "spline",
            "-dof",
            "12",
            "-in",
            str(anat_layout["t1"]),
            "-ref",
            mni_ref,
            "-omat",
            str(anat_layout["t1_to_std_mat"]),
            "-out",
            str(anat_layout["data_t1_dir"] / "T1_2_std.nii.gz"),
        ]
        rc = self._run_tool(flirt_cmd, env=env)
        if rc != 0:
            return rc

        inv_cmd = [
            convert_xfm_bin,
            "-inverse",
            str(anat_layout["t1_to_std_mat"]),
            "-omat",
            str(anat_layout["std_to_t1_mat"]),
        ]
        rc = self._run_tool(inv_cmd, env=env)
        if rc != 0:
            return rc

        fnirt_cmd = [
            fnirt_bin,
            f"--in={anat_layout['t1']}",
            f"--ref={mni_ref}",
            f"--aff={anat_layout['t1_to_std_mat']}",
            f"--config={fnirt_cnf}",
            f"--refmask={ref_mask}",
            f"--cout={anat_layout['t1_to_std_warp_coeff']}",
            f"--fout={anat_layout['t1_to_std_warp_field']}",
            f"--jout={anat_layout['t1_to_std_warp_jac']}",
            f"--iout={anat_layout['t1_to_std_warped']}",
            "--interp=spline",
        ]
        rc = self._run_tool(fnirt_cmd, env=env)
        return rc

    def link_anat_to_sessions(
        self,
        subject_anat_root: Path,
        sessions: List[BRCDMRISessionInput],
    ) -> int:
        """Symlink shared subject anatMRI/ into each multi-session directory.

        Parameters
        ------------
        subject_anat_root: Path
            Path to shared subject analysis/anatMRI directory.
        sessions: List[BRCDMRISessionInput]
            Discovered session inputs for this subject.

        Returns
        --------
            int: integer object
                Number of session symlinks created or verified.
        """
        linked = 0
        for ses in sessions:
            ses_anat = Path(ses.subject_output_dir) / "analysis" / "anatMRI"
            if ses_anat.resolve() == subject_anat_root.resolve():
                continue
            ses_anat.parent.mkdir(parents=True, exist_ok=True)
            if ses_anat.is_symlink() or ses_anat.exists():
                if ses_anat.is_symlink():
                    ses_anat.unlink()
                else:
                    shutil.rmtree(ses_anat)
            ses_anat.symlink_to(subject_anat_root.resolve())
            linked += 1
        return linked

    def run_bridge(
        self,
        subject_dir: Path,
        work_dir: Path,
        config: BRCDMRIConfig,
        resolver: BRCDMRIPathResolver,
        env: Dict[str, str],
        t1w_path: Optional[Path] = None,
        fastsurfer_subject_dir: Optional[Path] = None,
        sessions: Optional[List[BRCDMRISessionInput]] = None,
    ) -> int:
        """Populate BRC analysis/anatMRI/T1/ using FastSurfer or SynthSeg.

        Parameters
        ------------
        subject_dir: Path
            Subject BRC output root (derivatives/brc_dmri/sub-XX).
        work_dir: Path
            Intermediate working directory for SynthSeg scratch outputs.
        config: BRCDMRIConfig
            Validated BRC dMRI configuration.
        resolver: BRCDMRIPathResolver
            Path resolver for BRC structural layout.
        env: Dict[str, str]
            Subprocess environment dictionary.
        t1w_path: Optional[Path]
            Input BIDS T1w NIfTI path (required for SynthSeg mode).
        fastsurfer_subject_dir: Optional[Path]
            FastSurfer subject directory (required for FastSurfer mode).
        sessions: Optional[List[BRCDMRISessionInput]]
            Optional session list for linking multi-session anatMRI/.

        Returns
        --------
            int: integer object
                Zero on success, non-zero on failure.
        """
        anat_layout = resolver.get_brc_anat_layout(subject_dir)
        self._ensure_anat_directories(anat_layout)

        if config.struct_source == BRCDMRIStructSource.FASTSURFER:
            if fastsurfer_subject_dir is None:
                raise ValueError(
                    "fastsurfer_subject_dir is required when "
                    "struct_source='fastsurfer'."
                )
            t1_src, seg_src, mask_src = self._resolve_fastsurfer_inputs(
                fastsurfer_subject_dir
            )
            self._extract_t1_and_masks(
                t1_source_path=t1_src,
                seg_path=seg_src,
                anat_layout=anat_layout,
                brain_mask_source=mask_src,
            )
        else:
            if t1w_path is None or not t1w_path.is_file():
                raise FileNotFoundError(
                    f"Valid T1w image required for SynthSeg bridge: {t1w_path}"
                )
            synth_dir = work_dir / "synthseg"
            synth_dir.mkdir(parents=True, exist_ok=True)
            seg_out = synth_dir / "synthseg_parc.nii.gz"
            t1_resamp = synth_dir / "t1_1mm.nii.gz"
            synth_cmd = self.build_synthseg_command(
                t1w_path=t1w_path,
                seg_output=seg_out,
                resample_output=t1_resamp,
                threads=config.threads,
                synthseg_fast=config.synthseg_fast,
            )
            rc = self._run_tool(synth_cmd, env=env)
            if rc != 0:
                return rc
            self._extract_t1_and_masks(
                t1_source_path=t1_resamp,
                seg_path=seg_out,
                anat_layout=anat_layout,
                brain_mask_source=None,
            )

        rc = self._reorient_anat_volumes(anat_layout=anat_layout, env=env)
        if rc != 0:
            return rc

        rc = self.compute_mni_warps(anat_layout=anat_layout, env=env)
        if rc != 0:
            return rc

        if sessions:
            self.link_anat_to_sessions(
                subject_anat_root=anat_layout["anat_root"],
                sessions=sessions,
            )
        return 0


class BRCDMRIRunner:
    """Executes BRC diffusion preprocessing stages with manifest tracking."""

    def __init__(self) -> None:
        """Initialize BRCDMRIRunner with class logger.

        Returns
        --------
            None: NoneType
                None return value.
        """
        self._logger = logging.getLogger(self.__class__.__name__)

    def prepare_environment(
        self, tmp_dir: Path, threads: int
    ) -> Dict[str, str]:
        """Prepare subprocess environment variables for BRC script execution.

        Parameters
        ------------
        tmp_dir: Path
            Project-local temporary directory path.
        threads: int
            Maximum CPU thread count.

        Returns
        --------
            Dict[str, str]: dictionary object
                Environment dictionary for subprocess execution.
        """
        tmp_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["TMPDIR"] = str(tmp_dir.resolve())
        env["OMP_NUM_THREADS"] = str(threads)
        env["OPENBLAS_NUM_THREADS"] = str(threads)
        env["MKL_NUM_THREADS"] = str(threads)
        env["FSLOUTPUTTYPE"] = env.get("FSLOUTPUTTYPE", "NIFTI_GZ")
        return env

    def initialize_session_directories(
        self,
        layout: Dict[str, Path],
        apply_topup: str,
        do_qc: bool,
    ) -> Path:
        """Create a clean BRC directory layout before Part 1 execution.

        Parameters
        ------------
        layout: Dict[str, Path]
            BRC internal directory mapping.
        apply_topup: str
            Whether topup directory is needed ('yes' or 'no').
        do_qc: bool
            Whether QC directory is needed.

        Returns
        --------
            Path: Path object
                Path to initialized log file.
        """
        if layout["raw_dmri"].exists():
            shutil.rmtree(layout["raw_dmri"])
        if layout["dmri_dir"].exists():
            shutil.rmtree(layout["dmri_dir"])

        layout["raw_dmri"].mkdir(parents=True, exist_ok=True)
        layout["log_dir"].mkdir(parents=True, exist_ok=True)
        layout["preproc_dir"].mkdir(parents=True, exist_ok=True)
        layout["processed_dir"].mkdir(parents=True, exist_ok=True)
        layout["eddy_dir"].mkdir(parents=True, exist_ok=True)
        layout["data_dir"].mkdir(parents=True, exist_ok=True)

        if apply_topup == "yes":
            layout["topup_dir"].mkdir(parents=True, exist_ok=True)
        if do_qc:
            layout["qc_dir"].mkdir(parents=True, exist_ok=True)

        log_file = layout["log_file"]
        log_file.touch(exist_ok=True)
        return log_file

    def save_manifest(
        self,
        manifest_path: Path,
        subject: str,
        sessions: List[BRCDMRISessionInput],
    ) -> Path:
        """Write discovered session inputs to a JSON manifest file.

        Parameters
        ------------
        manifest_path: Path
            Destination path for manifest JSON.
        subject: str
            Subject identifier string.
        sessions: List[BRCDMRISessionInput]
            List of discovered session input objects.

        Returns
        --------
            Path: Path object
                Path to written manifest file.
        """
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "subject": subject.replace("sub-", "").strip(),
            "sessions": [item.to_dict() for item in sessions],
        }
        manifest_path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        return manifest_path

    def load_manifest(self, manifest_path: Path) -> List[BRCDMRISessionInput]:
        """Load session input objects from a JSON manifest file.

        Parameters
        ------------
        manifest_path: Path
            Path to manifest JSON written by Part 1.

        Returns
        --------
            List[BRCDMRISessionInput]: list of BRCDMRISessionInput objects
                Deserialized session input records.
        """
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"BRC dMRI manifest file not found: {manifest_path}"
            )
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        sessions = [
            BRCDMRISessionInput.from_dict(item)
            for item in payload.get("sessions", [])
        ]
        return sessions

    def generate_summary_report(
        self,
        report_path: Path,
        subject: str,
        sessions: List[BRCDMRISessionInput],
        resolver: BRCDMRIPathResolver,
    ) -> Path:
        """Write an HTML summary report for completed BRC dMRI outputs.

        Parameters
        ------------
        report_path: Path
            Destination HTML report file path.
        subject: str
            Subject identifier string.
        sessions: List[BRCDMRISessionInput]
            Completed session input records.
        resolver: BRCDMRIPathResolver
            Path resolver for locating output artifacts.

        Returns
        --------
            Path: Path object
                Path to generated HTML report file.
        """
        clean_sub = subject.replace("sub-", "").strip()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        rows: List[str] = []
        for ses in sessions:
            layout = resolver.get_brc_layout(Path(ses.subject_output_dir))
            label = ses.session_label or "single-session"
            qc_pdf = layout["qc_dir"] / "qc.pdf"
            qc_status = str(qc_pdf) if qc_pdf.is_file() else "Not generated"
            rows.append(
                "<tr>"
                f"<td>{label}</td>"
                f"<td>{ses.pe_dir}</td>"
                f"<td>{ses.echospacing:.6f} s</td>"
                f"<td>{ses.apply_topup}</td>"
                f"<td>{layout['data_dir']}</td>"
                f"<td>{qc_status}</td>"
                "</tr>"
            )

        html_content = (
            "<!DOCTYPE html>\n"
            "<html lang='en'>\n"
            "<head><meta charset='utf-8'>"
            f"<title>BRC dMRI Report - sub-{clean_sub}</title></head>\n"
            "<body>\n"
            f"<h1>BRC Diffusion MRI Preprocessing Report: sub-{clean_sub}</h1>\n"
            "<table border='1' cellpadding='6' cellspacing='0'>\n"
            "<thead><tr>"
            "<th>Session</th><th>PE Axis</th><th>Echo Spacing</th>"
            "<th>Topup</th><th>Processed Data</th><th>Eddy QC</th>"
            "</tr></thead>\n"
            f"<tbody>{''.join(rows)}</tbody>\n"
            "</table>\n"
            "</body>\n"
            "</html>\n"
        )
        report_path.write_text(html_content, encoding="utf-8")
        return report_path

    def _run_subprocess(
        self, command: List[str], env: Dict[str, str]
    ) -> int:
        """Execute a single BRC stage shell command via subprocess.

        Parameters
        ------------
        command: List[str]
            Command token list to execute.
        env: Dict[str, str]
            Subprocess environment dictionary.

        Returns
        --------
            int: integer object
                Process exit status code.
        """
        self._logger.info("Executing BRC dMRI command: %s", " ".join(command))
        result = subprocess.run(command, env=env, check=False)
        if result.returncode != 0:
            self._logger.error(
                "BRC dMRI command failed with exit code %d", result.returncode
            )
        return int(result.returncode)

    def run_stage(
        self,
        stage: BRCDMRIStage,
        bids_dir: Path,
        output_dir: Path,
        subject: str,
        work_dir: Path,
        config: BRCDMRIConfig,
        manifest_path: Optional[Path] = None,
        marker_path: Optional[Path] = None,
        report_path: Optional[Path] = None,
        t1w_path: Optional[Path] = None,
        fastsurfer_subject_dir: Optional[Path] = None,
    ) -> int:
        """Execute one stage (part1-part4 or struct_bridge) for a subject.

        Parameters
        ------------
        stage: BRCDMRIStage
            Stage enum member to run.
        bids_dir: Path
            BIDS dataset root directory.
        output_dir: Path
            BRC dMRI derivatives root directory.
        subject: str
            Subject identifier string.
        work_dir: Path
            Intermediate working directory for staged files.
        config: BRCDMRIConfig
            Validated BRC dMRI configuration.
        manifest_path: Optional[Path]
            Path to manifest JSON shared across diffusion stages.
        marker_path: Optional[Path]
            Optional completion marker path touched on success.
        report_path: Optional[Path]
            Optional HTML summary report path (written on Part 3).
        t1w_path: Optional[Path]
            Optional BIDS T1w path (for SynthSeg structural bridge).
        fastsurfer_subject_dir: Optional[Path]
            Optional FastSurfer subject directory (for FastSurfer bridge).

        Returns
        --------
            int: integer object
                Exit code (0 on success, non-zero on failure).
        """
        config.validate()
        resolver = BRCDMRIPathResolver(derivatives_dir=str(output_dir.parent))
        env = self.prepare_environment(
            tmp_dir=Path(config.tmp_dir), threads=config.threads
        )
        clean_sub = subject.replace("sub-", "").strip()
        subject_dir = output_dir / f"sub-{clean_sub}"

        if stage == BRCDMRIStage.STRUCT_BRIDGE:
            bridge = BRCDMRIStructuralBridge()
            exit_code = bridge.run_bridge(
                subject_dir=subject_dir,
                work_dir=work_dir,
                config=config,
                resolver=resolver,
                env=env,
                t1w_path=t1w_path,
                fastsurfer_subject_dir=fastsurfer_subject_dir,
            )
            if exit_code != 0:
                return exit_code
            if marker_path is not None:
                marker_path.parent.mkdir(parents=True, exist_ok=True)
                marker_path.touch(exist_ok=True)
            return 0

        if manifest_path is None:
            raise ValueError(
                f"manifest_path is required for stage '{stage.value}'"
            )

        builder = BRCDMRICommandBuilder(config=config)
        scripts_dir = builder.resolve_scripts_dir(env=env)

        if stage == BRCDMRIStage.PART1:
            discoverer = BRCDMRIInputDiscoverer(config=config)
            sessions = discoverer.discover_subject_sessions(
                bids_dir=bids_dir,
                output_dir=output_dir,
                subject=subject,
                work_dir=work_dir,
            )
            self.save_manifest(
                manifest_path=manifest_path,
                subject=subject,
                sessions=sessions,
            )
        else:
            sessions = self.load_manifest(manifest_path=manifest_path)

        if stage == BRCDMRIStage.PART4:
            bridge = BRCDMRIStructuralBridge()
            subject_anat = resolver.get_brc_anat_layout(subject_dir)[
                "anat_root"
            ]
            bridge.link_anat_to_sessions(
                subject_anat_root=subject_anat, sessions=sessions
            )

        start_time = int(time.time())
        for session_input in sessions:
            ses_root = Path(session_input.subject_output_dir)
            layout = resolver.get_brc_layout(ses_root)
            if stage == BRCDMRIStage.PART1:
                self.initialize_session_directories(
                    layout=layout,
                    apply_topup=session_input.apply_topup,
                    do_qc=config.qc,
                )
                command = builder.build_part1_command(
                    scripts_dir=scripts_dir,
                    session_input=session_input,
                    layout=layout,
                )
            elif stage == BRCDMRIStage.PART2:
                if config.qc:
                    layout["qc_dir"].mkdir(parents=True, exist_ok=True)
                command = builder.build_part2_command(
                    scripts_dir=scripts_dir,
                    session_input=session_input,
                    layout=layout,
                )
            elif stage == BRCDMRIStage.PART3:
                command = builder.build_part3_command(
                    scripts_dir=scripts_dir,
                    session_input=session_input,
                    layout=layout,
                )
            else:
                layout["reg_dir"].mkdir(parents=True, exist_ok=True)
                layout["data2str_dir"].mkdir(parents=True, exist_ok=True)
                layout["data2std_dir"].mkdir(parents=True, exist_ok=True)
                anat_layout = resolver.get_brc_anat_layout(ses_root)
                command = builder.build_part4_command(
                    scripts_dir=scripts_dir,
                    session_input=session_input,
                    layout=layout,
                    anat_layout=anat_layout,
                    subject=subject,
                    start_time=start_time,
                )

            exit_code = self._run_subprocess(command=command, env=env)
            if exit_code != 0:
                return exit_code

            if stage == BRCDMRIStage.PART3:
                layout["log_dir"].mkdir(parents=True, exist_ok=True)
                (layout["log_dir"] / ".DIFF_SUCCESS").touch(exist_ok=True)

        if stage == BRCDMRIStage.PART3 and report_path is not None:
            self.generate_summary_report(
                report_path=report_path,
                subject=subject,
                sessions=sessions,
                resolver=resolver,
            )

        if marker_path is not None:
            marker_path.parent.mkdir(parents=True, exist_ok=True)
            marker_path.touch(exist_ok=True)

        return 0


class BRCDMRIApp:
    """Command line application wrapper for BRC dMRI stage execution."""

    def __init__(self) -> None:
        """Initialize BRCDMRIApp with runner instance.

        Returns
        --------
            None: NoneType
                None return value.
        """
        self._runner = BRCDMRIRunner()

    def build_parser(self) -> argparse.ArgumentParser:
        """Build argument parser for BRC dMRI helper CLI.

        Returns
        --------
            argparse.ArgumentParser: ArgumentParser object
                Configured CLI argument parser.
        """
        parser = argparse.ArgumentParser(
            description="Mindquad wrapper for BRC diffusion MRI preprocessing."
        )
        parser.add_argument(
            "--stage",
            type=str,
            required=True,
            choices=["part1", "part2", "part3", "struct_bridge", "part4"],
            help="BRC diffusion pipeline stage to execute.",
        )
        parser.add_argument(
            "--bids-dir",
            type=Path,
            required=True,
            help="Path to BIDS dataset root directory.",
        )
        parser.add_argument(
            "--output-dir",
            type=Path,
            required=True,
            help="Path to BRC dMRI derivatives root directory.",
        )
        parser.add_argument(
            "--subject",
            type=str,
            required=True,
            help="Subject identifier (with or without 'sub-' prefix).",
        )
        parser.add_argument(
            "--work-dir",
            type=Path,
            default=Path("work/brc_dmri"),
            help="Intermediate working directory for staged files.",
        )
        parser.add_argument(
            "--manifest",
            type=Path,
            default=None,
            help="Path to manifest JSON shared across diffusion stages.",
        )
        parser.add_argument(
            "--marker",
            type=Path,
            default=None,
            help="Optional completion marker path.",
        )
        parser.add_argument(
            "--report",
            type=Path,
            default=None,
            help="Optional HTML summary report path (Part 3).",
        )
        parser.add_argument(
            "--threads",
            type=int,
            default=2,
            help="CPU thread count.",
        )
        parser.add_argument(
            "--echospacing",
            type=str,
            default="",
            help="Optional echo spacing override in seconds.",
        )
        parser.add_argument(
            "--pe-dir",
            type=str,
            default="",
            help="Optional PE axis override (1=LR/RL, 2=AP/PA).",
        )
        parser.add_argument(
            "--p-im",
            type=int,
            default=1,
            help="In-plane parallel imaging factor.",
        )
        parser.add_argument(
            "--cm-flag",
            type=int,
            default=2,
            help="CombineMatchedFlag (0, 1, or 2).",
        )
        parser.add_argument(
            "--b0dist",
            type=int,
            default=150,
            help="Minimum spacing in volumes between extracted b0s.",
        )
        parser.add_argument(
            "--b0maxbval",
            type=int,
            default=50,
            help="Maximum b-value treated as b0.",
        )
        parser.add_argument(
            "--dtimaxshell",
            type=int,
            default=1500,
            help="Maximum b-value shell used for dtifit.",
        )
        parser.add_argument(
            "--mppca",
            type=str,
            default="false",
            help="Enable MP-PCA denoising (true/false).",
        )
        parser.add_argument(
            "--unring",
            type=str,
            default="false",
            help="Enable Gibbs unringing (true/false).",
        )
        parser.add_argument(
            "--qc",
            type=str,
            default="true",
            help="Enable eddy_quad QC (true/false).",
        )
        parser.add_argument(
            "--slice2vol",
            type=str,
            default="false",
            help="Enable slice-to-volume motion correction (true/false).",
        )
        parser.add_argument(
            "--movebysusceptibility",
            type=str,
            default="false",
            help="Enable move-by-susceptibility estimation (true/false).",
        )
        parser.add_argument(
            "--hires",
            type=str,
            default="false",
            help="Enable high-resolution mode (true/false).",
        )
        parser.add_argument(
            "--use-topup",
            type=str,
            default="",
            help="Optional path to precomputed topup folder.",
        )
        parser.add_argument(
            "--struct-source",
            type=str,
            default="fastsurfer",
            choices=["fastsurfer", "synthseg"],
            help="Structural bridge source ('fastsurfer' or 'synthseg').",
        )
        parser.add_argument(
            "--synthseg-fast",
            type=str,
            default="true",
            help="Pass --fast to mri_synthseg (true/false).",
        )
        parser.add_argument(
            "--reg-dof",
            type=int,
            default=6,
            help="Degrees of freedom for diff_reg.sh FLIRT/BBR.",
        )
        parser.add_argument(
            "--t1",
            type=str,
            default="",
            help="Optional BIDS T1w NIfTI path for SynthSeg bridge.",
        )
        parser.add_argument(
            "--fastsurfer-dir",
            type=str,
            default="",
            help="Optional FastSurfer subject directory for FastSurfer bridge.",
        )
        parser.add_argument(
            "--tmp-dir",
            type=Path,
            default=Path(".tmp"),
            help="Project-local temporary directory.",
        )
        parser.add_argument(
            "--brc-dir",
            type=str,
            default="",
            help="Optional BRC_pipeline installation directory override.",
        )
        return parser

    def _parse_bool_flag(self, raw_value: str) -> bool:
        """Parse a string CLI boolean flag into a Python bool.

        Parameters
        ------------
        raw_value: str
            Raw string flag ('true', 'yes', '1', 'false', 'no', '0').

        Returns
        --------
            bool: boolean object
                Parsed boolean value.
        """
        return str(raw_value).strip().lower() in ("1", "true", "yes", "on")

    def run_cli(self, argv: Optional[List[str]] = None) -> int:
        """Parse CLI arguments and run the requested BRC dMRI stage.

        Parameters
        ------------
        argv: Optional[List[str]]
            Optional argument token list. Defaults to sys.argv[1:].

        Returns
        --------
            int: integer object
                Process exit status code.
        """
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
        parser = self.build_parser()
        args = parser.parse_args(argv)

        echospacing_val = (
            float(args.echospacing) if str(args.echospacing).strip() else None
        )
        pe_dir_val = (
            str(args.pe_dir).strip() if str(args.pe_dir).strip() else None
        )
        brc_dir_val = (
            str(args.brc_dir).strip() if str(args.brc_dir).strip() else None
        )

        config = BRCDMRIConfig(
            threads=args.threads,
            echospacing=echospacing_val,
            pe_dir=pe_dir_val,
            p_im=args.p_im,
            cm_flag=args.cm_flag,
            b0dist=args.b0dist,
            b0maxbval=args.b0maxbval,
            dtimaxshell=args.dtimaxshell,
            mppca=self._parse_bool_flag(args.mppca),
            unring=self._parse_bool_flag(args.unring),
            qc=self._parse_bool_flag(args.qc),
            slice2vol=self._parse_bool_flag(args.slice2vol),
            movebysusceptibility=self._parse_bool_flag(
                args.movebysusceptibility
            ),
            hires=self._parse_bool_flag(args.hires),
            use_topup=args.use_topup,
            struct_source=args.struct_source,
            synthseg_fast=self._parse_bool_flag(args.synthseg_fast),
            reg_dof=args.reg_dof,
            tmp_dir=str(args.tmp_dir),
            brc_dir=brc_dir_val,
        )

        t1_path = Path(args.t1) if str(args.t1).strip() else None
        fs_dir = (
            Path(args.fastsurfer_dir)
            if str(args.fastsurfer_dir).strip()
            else None
        )

        stage = BRCDMRIStage.from_value(args.stage)
        exit_code = self._runner.run_stage(
            stage=stage,
            bids_dir=args.bids_dir,
            output_dir=args.output_dir,
            subject=args.subject,
            work_dir=args.work_dir,
            config=config,
            manifest_path=args.manifest,
            marker_path=args.marker,
            report_path=args.report,
            t1w_path=t1_path,
            fastsurfer_subject_dir=fs_dir,
        )
        return exit_code


def main() -> None:
    """Main entry point for BRC dMRI helper CLI.

    Returns
    --------
        None: NoneType
            Exits the process with the CLI status code.
    """
    app = BRCDMRIApp()
    sys.exit(app.run_cli())


if __name__ == "__main__":
    main()
