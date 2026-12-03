"""Unit tests for BRC diffusion MRI helper classes, discovery, and CLI."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import nibabel as nib
import numpy as np

from mindquad.workflow.scripts.brc_dmri_helper import (
    BRCDMRIApp,
    BRCDMRICombineMatchedFlag,
    BRCDMRICommandBuilder,
    BRCDMRIConfig,
    BRCDMRIInputDiscoverer,
    BRCDMRIPathResolver,
    BRCDMRIPhaseEncodingAxis,
    BRCDMRIRunner,
    BRCDMRISessionInput,
    BRCDMRIStage,
    BRCDMRIStructSource,
    BRCDMRIStructuralBridge,
)


class TestBRCDMRIEnums(unittest.TestCase):
    """Test cases for BRC dMRI enumeration classes."""

    def test_stage_from_value(self) -> None:
        """Verify BRCDMRIStage parsing for strings, enums, and invalid inputs.

        Returns
        --------
            None: NoneType
                None return value.
        """
        self.assertEqual(BRCDMRIStage.from_value("part1"), BRCDMRIStage.PART1)
        self.assertEqual(
            BRCDMRIStage.from_value(" PART2 "), BRCDMRIStage.PART2
        )
        self.assertEqual(
            BRCDMRIStage.from_value(BRCDMRIStage.PART3), BRCDMRIStage.PART3
        )
        self.assertEqual(
            BRCDMRIStage.from_value("struct_bridge"),
            BRCDMRIStage.STRUCT_BRIDGE,
        )
        self.assertEqual(
            BRCDMRIStage.from_value("part4"), BRCDMRIStage.PART4
        )
        with self.assertRaises(ValueError):
            BRCDMRIStage.from_value("part5")
        with self.assertRaises(ValueError):
            BRCDMRIStage.from_value(1)

    def test_struct_source_from_value(self) -> None:
        """Verify BRCDMRIStructSource parsing and validation.

        Returns
        --------
            None: NoneType
                None return value.
        """
        self.assertEqual(
            BRCDMRIStructSource.from_value("fastsurfer"),
            BRCDMRIStructSource.FASTSURFER,
        )
        self.assertEqual(
            BRCDMRIStructSource.from_value(" SynthSeg "),
            BRCDMRIStructSource.SYNTHSEG,
        )
        with self.assertRaises(ValueError):
            BRCDMRIStructSource.from_value("fsl_fast")

    def test_phase_encoding_axis_from_value(self) -> None:
        """Verify BRCDMRIPhaseEncodingAxis parsing across ints and labels.

        Returns
        --------
            None: NoneType
                None return value.
        """
        self.assertEqual(
            BRCDMRIPhaseEncodingAxis.from_value(1),
            BRCDMRIPhaseEncodingAxis.LR_RL,
        )
        self.assertEqual(
            BRCDMRIPhaseEncodingAxis.from_value("i-"),
            BRCDMRIPhaseEncodingAxis.LR_RL,
        )
        self.assertEqual(
            BRCDMRIPhaseEncodingAxis.from_value(2),
            BRCDMRIPhaseEncodingAxis.AP_PA,
        )
        self.assertEqual(
            BRCDMRIPhaseEncodingAxis.from_value("AP/PA"),
            BRCDMRIPhaseEncodingAxis.AP_PA,
        )
        self.assertEqual(
            BRCDMRIPhaseEncodingAxis.from_value("j"),
            BRCDMRIPhaseEncodingAxis.AP_PA,
        )
        with self.assertRaises(ValueError):
            BRCDMRIPhaseEncodingAxis.from_value(3)
        with self.assertRaises(ValueError):
            BRCDMRIPhaseEncodingAxis.from_value(True)
        with self.assertRaises(ValueError):
            BRCDMRIPhaseEncodingAxis.from_value("z")

    def test_combine_matched_flag_from_value(self) -> None:
        """Verify BRCDMRICombineMatchedFlag validation.

        Returns
        --------
            None: NoneType
                None return value.
        """
        self.assertEqual(
            BRCDMRICombineMatchedFlag.from_value(0),
            BRCDMRICombineMatchedFlag.ALL_WITH_COMBINED,
        )
        self.assertEqual(
            BRCDMRICombineMatchedFlag.from_value("1"),
            BRCDMRICombineMatchedFlag.MATCHED_COMBINED,
        )
        self.assertEqual(
            BRCDMRICombineMatchedFlag.from_value(2),
            BRCDMRICombineMatchedFlag.ALL_UNCOMBINED,
        )
        with self.assertRaises(ValueError):
            BRCDMRICombineMatchedFlag.from_value(5)
        with self.assertRaises(ValueError):
            BRCDMRICombineMatchedFlag.from_value(False)


class TestBRCDMRIConfig(unittest.TestCase):
    """Test cases for BRCDMRIConfig validation and properties."""

    def test_defaults_valid(self) -> None:
        """Verify default BRCDMRIConfig values validate cleanly.

        Returns
        --------
            None: NoneType
                None return value.
        """
        cfg = BRCDMRIConfig()
        self.assertTrue(cfg.validate())
        self.assertEqual(cfg.threads, 2)
        self.assertEqual(cfg.p_im, 1)
        self.assertEqual(cfg.cm_flag, BRCDMRICombineMatchedFlag.ALL_UNCOMBINED)
        self.assertEqual(cfg.b0dist, 150)
        self.assertEqual(cfg.b0maxbval, 50)
        self.assertEqual(cfg.dtimaxshell, 1500)
        self.assertFalse(cfg.mppca)
        self.assertFalse(cfg.unring)
        self.assertTrue(cfg.qc)
        self.assertFalse(cfg.slice2vol)
        self.assertFalse(cfg.movebysusceptibility)
        self.assertFalse(cfg.hires)

    def test_invalid_values_raise(self) -> None:
        """Verify invalid parameter values trigger ValueError on validate.

        Returns
        --------
            None: NoneType
                None return value.
        """
        with self.assertRaises(ValueError):
            BRCDMRIConfig(threads=0).validate()
        with self.assertRaises(ValueError):
            BRCDMRIConfig(echospacing=-0.0005).validate()
        with self.assertRaises(ValueError):
            BRCDMRIConfig(p_im=0).validate()
        with self.assertRaises(ValueError):
            BRCDMRIConfig(b0dist=0).validate()
        with self.assertRaises(ValueError):
            BRCDMRIConfig(b0maxbval=-1).validate()
        with self.assertRaises(ValueError):
            BRCDMRIConfig(dtimaxshell=0).validate()
        with self.assertRaises(ValueError):
            BRCDMRIConfig(reg_dof=8).validate()


class TestBRCDMRIPathResolver(unittest.TestCase):
    """Test cases for BRCDMRIPathResolver."""

    def test_path_resolution(self) -> None:
        """Verify subject, session, marker, report, and layout path outputs.

        Returns
        --------
            None: NoneType
                None return value.
        """
        resolver = BRCDMRIPathResolver(derivatives_dir="/data/derivatives")
        self.assertEqual(
            resolver.brc_dmri_dir, Path("/data/derivatives/brc_dmri")
        )
        self.assertEqual(
            resolver.get_subject_dir("sub-01"),
            Path("/data/derivatives/brc_dmri/sub-01"),
        )
        self.assertEqual(
            resolver.get_session_dir("01", "ses-02"),
            Path("/data/derivatives/brc_dmri/sub-01/ses-02"),
        )
        self.assertEqual(
            resolver.get_stage_marker("01", BRCDMRIStage.PART1),
            Path("/data/derivatives/brc_dmri/sub-01/.brc_dmri_part1_complete"),
        )
        self.assertEqual(
            resolver.get_stage_marker("01", BRCDMRIStage.PART2),
            Path("/data/derivatives/brc_dmri/sub-01/.brc_dmri_part2_complete"),
        )
        self.assertEqual(
            resolver.get_stage_marker("01", BRCDMRIStage.PART3),
            Path("/data/derivatives/brc_dmri/sub-01/.brc_dmri_complete"),
        )
        self.assertEqual(
            resolver.get_stage_marker("01", BRCDMRIStage.STRUCT_BRIDGE),
            Path(
                "/data/derivatives/brc_dmri/sub-01/"
                ".brc_dmri_struct_bridge_complete"
            ),
        )
        self.assertEqual(
            resolver.get_stage_marker("01", BRCDMRIStage.PART4),
            Path("/data/derivatives/brc_dmri/sub-01/.brc_dmri_reg_complete"),
        )
        anat_layout = resolver.get_brc_anat_layout(Path("/out/sub-01"))
        self.assertEqual(
            anat_layout["t1_wm_mask"],
            Path(
                "/out/sub-01/analysis/anatMRI/T1/processed/seg/"
                "tissue/sing_chan/T1_WM_mask.nii.gz"
            ),
        )
        self.assertEqual(
            anat_layout["t1_to_std_warp_field"],
            Path(
                "/out/sub-01/analysis/anatMRI/T1/preproc/reg/"
                "T1_2_std_warp_field.nii.gz"
            ),
        )
        self.assertEqual(
            resolver.get_subject_html_report("01"),
            Path("/data/derivatives/brc_dmri/sub-01.html"),
        )
        layout = resolver.get_brc_layout(Path("/out/sub-01"))
        self.assertEqual(layout["raw_dmri"], Path("/out/sub-01/raw/dMRI"))
        self.assertEqual(
            layout["data_dir"],
            Path("/out/sub-01/analysis/dMRI/processed/data"),
        )
        self.assertEqual(
            layout["topup_dir"],
            Path("/out/sub-01/analysis/dMRI/preproc/topup"),
        )


class TestBRCDMRIInputDiscoverer(unittest.TestCase):
    """Test cases for BIDS DWI discovery and metadata extraction."""

    def _write_dummy_nifti(
        self, path: Path, shape: tuple = (10, 12, 8, 4)
    ) -> None:
        """Create a minimal synthetic NIfTI file at the specified path.

        Parameters
        ------------
        path: Path
            Destination NIfTI file path.
        shape: tuple
            Array dimensions for synthetic NIfTI volume.

        Returns
        --------
            None: NoneType
                None return value.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        img = nib.Nifti1Image(np.zeros(shape, dtype=np.float32), np.eye(4))
        nib.save(img, str(path))

    def _write_dwi_bundle(
        self,
        dwi_dir: Path,
        stem: str,
        metadata: dict,
        shape: tuple = (10, 12, 8, 4),
    ) -> Path:
        """Create synthetic DWI NIfTI, bval, bvec, and JSON sidecar files.

        Parameters
        ------------
        dwi_dir: Path
            Target BIDS dwi/ directory.
        stem: str
            Filename stem without extensions.
        metadata: dict
            JSON sidecar dictionary.
        shape: tuple
            Volume shape tuple.

        Returns
        --------
            Path: Path object
                Path to created DWI NIfTI file.
        """
        nifti_path = dwi_dir / f"{stem}.nii.gz"
        self._write_dummy_nifti(nifti_path, shape=shape)
        num_vols = shape[3] if len(shape) >= 4 else 1
        bvals = " ".join(["0"] + ["1000"] * (num_vols - 1))
        bvecs = " ".join(["0"] * num_vols)
        (dwi_dir / f"{stem}.bval").write_text(f"{bvals}\n", encoding="utf-8")
        (dwi_dir / f"{stem}.bvec").write_text(
            f"{bvecs}\n{bvecs}\n{bvecs}\n", encoding="utf-8"
        )
        (dwi_dir / f"{stem}.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
        return nifti_path

    def test_discover_paired_ap_pa_dwi_with_padding(self) -> None:
        """Verify AP/PA pairing pads unequal run counts with EMPTY.

        Returns
        --------
            None: NoneType
                None return value.
        """
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            dwi_dir = tmp_path / "bids" / "sub-01" / "dwi"
            ap_1 = self._write_dwi_bundle(
                dwi_dir,
                "sub-01_dir-AP_run-1_dwi",
                {
                    "PhaseEncodingDirection": "j-",
                    "EffectiveEchoSpacing": 0.00069,
                    "SliceTiming": [0.0, 0.5, 0.25, 0.75],
                },
            )
            ap_2 = self._write_dwi_bundle(
                dwi_dir,
                "sub-01_dir-AP_run-2_dwi",
                {
                    "PhaseEncodingDirection": "j-",
                    "EffectiveEchoSpacing": 0.00069,
                },
            )
            pa_1 = self._write_dwi_bundle(
                dwi_dir,
                "sub-01_dir-PA_run-1_dwi",
                {
                    "PhaseEncodingDirection": "j",
                    "EffectiveEchoSpacing": 0.00069,
                },
            )

            discoverer = BRCDMRIInputDiscoverer()
            sessions = discoverer.discover_subject_sessions(
                bids_dir=tmp_path / "bids",
                output_dir=tmp_path / "derivatives" / "brc_dmri",
                subject="01",
                work_dir=tmp_path / "work",
            )
            self.assertEqual(len(sessions), 1)
            ses = sessions[0]
            self.assertIsNone(ses.session_label)
            self.assertEqual(ses.pe_dir, 2)
            self.assertAlmostEqual(ses.echospacing, 0.00069)
            self.assertEqual(ses.apply_topup, "yes")
            self.assertEqual(ses.input_images, f"{ap_1}@{ap_2}")
            self.assertEqual(ses.input_images_2, f"{pa_1}@EMPTY")
            self.assertTrue(ses.slspec.endswith("sub-01_dir-AP_run-1_dwi.json"))

    def test_discover_single_pe_with_reverse_fmap_staging(self) -> None:
        """Verify reverse-PE fmap EPI is staged with synthetic bval/bvec.

        Returns
        --------
            None: NoneType
                None return value.
        """
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            sub_dir = tmp_path / "bids" / "sub-01"
            dwi_dir = sub_dir / "dwi"
            fmap_dir = sub_dir / "fmap"

            dwi_path = self._write_dwi_bundle(
                dwi_dir,
                "sub-01_dir-AP_dwi",
                {
                    "PhaseEncodingDirection": "j-",
                    "TotalReadoutTime": 0.055,
                },
                shape=(10, 12, 8, 6),
            )
            fmap_path = fmap_dir / "sub-01_acq-dwi_dir-PA_epi.nii.gz"
            self._write_dummy_nifti(fmap_path, shape=(10, 12, 8, 2))
            (fmap_dir / "sub-01_acq-dwi_dir-PA_epi.json").write_text(
                json.dumps(
                    {
                        "PhaseEncodingDirection": "j",
                        "IntendedFor": ["dwi/sub-01_dir-AP_dwi.nii.gz"],
                    }
                ),
                encoding="utf-8",
            )

            discoverer = BRCDMRIInputDiscoverer()
            sessions = discoverer.discover_subject_sessions(
                bids_dir=tmp_path / "bids",
                output_dir=tmp_path / "derivatives" / "brc_dmri",
                subject="sub-01",
                work_dir=tmp_path / "work",
            )
            self.assertEqual(len(sessions), 1)
            ses = sessions[0]
            self.assertEqual(ses.input_images, str(dwi_path))
            self.assertEqual(ses.apply_topup, "yes")
            # TotalReadoutTime 0.055 / (dim2=12 - 1) = 0.005
            self.assertAlmostEqual(ses.echospacing, 0.005)
            staged_path = Path(ses.input_images_2)
            self.assertTrue(staged_path.is_file())
            staged_bval = staged_path.with_name(
                "sub-01_acq-dwi_dir-PA_epi.bval"
            )
            staged_bvec = staged_path.with_name(
                "sub-01_acq-dwi_dir-PA_epi.bvec"
            )
            self.assertEqual(
                staged_bval.read_text(encoding="utf-8").strip(), "0 0"
            )
            self.assertEqual(
                len(staged_bvec.read_text(encoding="utf-8").strip().splitlines()),
                3,
            )

    def test_discover_reverse_fmap_preserves_existing_bval_bvec(self) -> None:
        """Verify reverse-PE fmap EPI with real bval/bvec is not overwritten.

        Returns
        --------
            None: NoneType
                None return value.
        """
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            sub_dir = tmp_path / "bids" / "sub-p103"
            dwi_dir = sub_dir / "dwi"
            fmap_dir = sub_dir / "fmap"

            self._write_dwi_bundle(
                dwi_dir,
                "sub-p103_dir-PA_dwi",
                {
                    "PhaseEncodingDirection": "j",
                    "EffectiveEchoSpacing": 0.000676,
                },
                shape=(10, 12, 8, 6),
            )
            fmap_path = fmap_dir / "sub-p103_acq-dwi_dir-AP_epi.nii.gz"
            self._write_dummy_nifti(fmap_path, shape=(10, 12, 8, 3))
            (fmap_dir / "sub-p103_acq-dwi_dir-AP_epi.bval").write_text(
                "0 0 2000\n", encoding="utf-8"
            )
            (fmap_dir / "sub-p103_acq-dwi_dir-AP_epi.bvec").write_text(
                "0 0 1\n0 0 0\n0 0 0\n", encoding="utf-8"
            )
            (fmap_dir / "sub-p103_acq-dwi_dir-AP_epi.json").write_text(
                json.dumps(
                    {
                        "PhaseEncodingDirection": "j-",
                        "IntendedFor": "dwi/sub-p103_dir-PA_dwi.nii.gz",
                    }
                ),
                encoding="utf-8",
            )

            discoverer = BRCDMRIInputDiscoverer()
            sessions = discoverer.discover_subject_sessions(
                bids_dir=tmp_path / "bids",
                output_dir=tmp_path / "derivatives" / "brc_dmri",
                subject="p103",
                work_dir=tmp_path / "work",
            )
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0].input_images_2, str(fmap_path))
            self.assertEqual(sessions[0].apply_topup, "yes")

    def test_discover_single_pe_without_reverse_skips_topup(self) -> None:
        """Verify single-PE dataset with no reverse scan sets apply_topup=no.

        Returns
        --------
            None: NoneType
                None return value.
        """
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            dwi_dir = tmp_path / "bids" / "sub-01" / "dwi"
            self._write_dwi_bundle(
                dwi_dir,
                "sub-01_dir-LR_dwi",
                {
                    "PhaseEncodingDirection": "i",
                    "EffectiveEchoSpacing": 0.0005,
                },
            )
            discoverer = BRCDMRIInputDiscoverer()
            sessions = discoverer.discover_subject_sessions(
                bids_dir=tmp_path / "bids",
                output_dir=tmp_path / "derivatives" / "brc_dmri",
                subject="01",
                work_dir=tmp_path / "work",
            )
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0].pe_dir, 1)
            self.assertEqual(sessions[0].input_images_2, "NONE")
            self.assertEqual(sessions[0].apply_topup, "no")

    def test_discover_multisession_subject(self) -> None:
        """Verify longitudinal multi-session subjects discover each session.

        Returns
        --------
            None: NoneType
                None return value.
        """
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            for ses_name in ("ses-01", "ses-02"):
                dwi_dir = tmp_path / "bids" / "sub-01" / ses_name / "dwi"
                self._write_dwi_bundle(
                    dwi_dir,
                    f"sub-01_{ses_name}_dir-AP_dwi",
                    {
                        "PhaseEncodingDirection": "j-",
                        "EffectiveEchoSpacing": 0.0006,
                    },
                )
            discoverer = BRCDMRIInputDiscoverer()
            sessions = discoverer.discover_subject_sessions(
                bids_dir=tmp_path / "bids",
                output_dir=tmp_path / "derivatives" / "brc_dmri",
                subject="01",
                work_dir=tmp_path / "work",
            )
            self.assertEqual(len(sessions), 2)
            self.assertEqual(sessions[0].session_label, "ses-01")
            self.assertEqual(sessions[1].session_label, "ses-02")
            self.assertTrue(
                sessions[0].subject_output_dir.endswith("sub-01/ses-01")
            )
            self.assertTrue(
                sessions[1].subject_output_dir.endswith("sub-01/ses-02")
            )


class TestBRCDMRICommandBuilder(unittest.TestCase):
    """Test cases for Part 1, Part 2, and Part 3 command assembly."""

    def _sample_session_and_layout(self) -> tuple:
        """Build sample BRCDMRISessionInput and layout dict for tests.

        Returns
        --------
            tuple: tuple of (BRCDMRISessionInput, dict)
                Sample session input and layout dictionary.
        """
        resolver = BRCDMRIPathResolver(derivatives_dir="/out/derivatives")
        layout = resolver.get_brc_layout(Path("/out/derivatives/brc_dmri/sub-01"))
        ses = BRCDMRISessionInput(
            session_label=None,
            subject_output_dir="/out/derivatives/brc_dmri/sub-01",
            input_images="/bids/sub-01/dwi/ap.nii.gz",
            input_images_2="/bids/sub-01/dwi/pa.nii.gz",
            apply_topup="yes",
            pe_dir=2,
            echospacing=0.00068,
            slspec="/bids/sub-01/dwi/ap.json",
        )
        return (ses, layout)

    def test_build_part1_command(self) -> None:
        """Verify Part 1 command tokens disable microstructure models.

        Returns
        --------
            None: NoneType
                None return value.
        """
        cfg = BRCDMRIConfig(mppca=True, unring=True, hires=True, p_im=2)
        builder = BRCDMRICommandBuilder(config=cfg)
        ses, layout = self._sample_session_and_layout()
        cmd = builder.build_part1_command(Path("/brc/scripts"), ses, layout)

        self.assertEqual(cmd[0], "bash")
        self.assertEqual(cmd[1], "/brc/scripts/dMRI_preproc_part_1.sh")
        self.assertIn("--donoddi=no", cmd)
        self.assertIn("--dodki=no", cmd)
        self.assertIn("--dowmti=no", cmd)
        self.assertIn("--dofwdti=no", cmd)
        self.assertIn("--domppca=yes", cmd)
        self.assertIn("--dounring=yes", cmd)
        self.assertIn("--hires=yes", cmd)
        self.assertIn("--pifactor=2", cmd)
        self.assertIn("--applytopup=yes", cmd)

    def test_build_part2_command(self) -> None:
        """Verify Part 2 command tokens handle slice2vol, slspec, and QC.

        Returns
        --------
            None: NoneType
                None return value.
        """
        cfg = BRCDMRIConfig(
            qc=True, slice2vol=True, movebysusceptibility=True
        )
        builder = BRCDMRICommandBuilder(config=cfg)
        ses, layout = self._sample_session_and_layout()
        cmd = builder.build_part2_command(Path("/brc/scripts"), ses, layout)

        self.assertEqual(cmd[1], "/brc/scripts/dMRI_preproc_part_2.sh")
        self.assertIn("--doqc=yes", cmd)
        self.assertIn("--slice2vol=yes", cmd)
        self.assertIn("--slspec=/bids/sub-01/dwi/ap.json", cmd)
        self.assertIn("--movebysuscept=yes", cmd)
        self.assertIn("--skip_preproc=no", cmd)

    def test_build_part2_slspec_none_when_slice2vol_disabled(self) -> None:
        """Verify Part 2 sets --slspec=NONE when slice2vol is False.

        Returns
        --------
            None: NoneType
                None return value.
        """
        cfg = BRCDMRIConfig(slice2vol=False)
        builder = BRCDMRICommandBuilder(config=cfg)
        ses, layout = self._sample_session_and_layout()
        cmd = builder.build_part2_command(Path("/brc/scripts"), ses, layout)
        self.assertIn("--slspec=NONE", cmd)

    def test_build_part3_command(self) -> None:
        """Verify Part 3 command runs eddy_postproc and DTI only.

        Returns
        --------
            None: NoneType
                None return value.
        """
        cfg = BRCDMRIConfig(cm_flag=1, dtimaxshell=1200)
        builder = BRCDMRICommandBuilder(config=cfg)
        ses, layout = self._sample_session_and_layout()
        cmd = builder.build_part3_command(Path("/brc/scripts"), ses, layout)

        self.assertEqual(cmd[1], "/brc/scripts/dMRI_preproc_part_3.sh")
        self.assertIn("--combinematched=1", cmd)
        self.assertIn("--dtimaxshell=1200", cmd)
        self.assertIn("--donoddi=no", cmd)
        self.assertIn("--dodki=no", cmd)
        self.assertIn("--dowmti=no", cmd)
        self.assertIn("--dofwdti=no", cmd)
        self.assertIn("--skip_preproc=no", cmd)

    def test_build_part4_command(self) -> None:
        """Verify Part 4 command runs diff_reg (--doreg=yes) only.

        Returns
        --------
            None: NoneType
                None return value.
        """
        cfg = BRCDMRIConfig(reg=True, reg_dof=6)
        builder = BRCDMRICommandBuilder(config=cfg)
        ses, layout = self._sample_session_and_layout()
        resolver = BRCDMRIPathResolver(derivatives_dir="/out/derivatives")
        anat_layout = resolver.get_brc_anat_layout(
            Path("/out/derivatives/brc_dmri/sub-01")
        )
        cmd = builder.build_part4_command(
            scripts_dir=Path("/brc/scripts"),
            session_input=ses,
            layout=layout,
            anat_layout=anat_layout,
            subject="01",
            start_time=1700000000,
        )
        self.assertEqual(cmd[1], "/brc/scripts/dMRI_preproc_part_4.sh")
        self.assertIn("--doreg=yes", cmd)
        self.assertIn("--dotbss=no", cmd)
        self.assertIn("--donoddi=no", cmd)
        self.assertIn("--doalps=no", cmd)
        self.assertIn("--doautoptx=no", cmd)
        self.assertIn("--doxtract=no", cmd)
        self.assertIn("--dof=6", cmd)
        self.assertIn(
            "--t1=/out/derivatives/brc_dmri/sub-01/"
            "analysis/anatMRI/T1/processed/data/T1",
            cmd,
        )
        self.assertIn(
            "--sinchant1folder=/out/derivatives/brc_dmri/sub-01/"
            "analysis/anatMRI/T1/processed/seg/tissue/sing_chan",
            cmd,
        )


class TestBRCDMRIStructuralBridge(unittest.TestCase):
    """Test cases for FastSurfer and SynthSeg structural bridge."""

    @patch("mindquad.workflow.scripts.brc_dmri_helper.subprocess.run")
    def test_fastsurfer_bridge_extracts_wm_and_runs_fsl_warps(
        self, mock_subproc: MagicMock
    ) -> None:
        """Verify FastSurfer bridge writes WM/brain masks and calls FLIRT/FNIRT.

        Parameters
        ------------
        mock_subproc: MagicMock
            Mocked subprocess.run function.

        Returns
        --------
            None: NoneType
                None return value.
        """
        mock_subproc.return_value = MagicMock(returncode=0)

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            fs_mri = tmp_path / "derivatives" / "fastsurfer" / "sub-01" / "mri"
            fs_mri.mkdir(parents=True, exist_ok=True)

            t1_vol = np.full((6, 6, 6), 100.0, dtype=np.float32)
            seg_vol = np.zeros((6, 6, 6), dtype=np.int16)
            seg_vol[1:5, 1:5, 1:5] = 1003  # cortical GM
            seg_vol[2:4, 2:4, 2:4] = 2     # Left cerebral WM
            seg_vol[4, 2, 2] = 41          # Right cerebral WM

            nib.save(
                nib.MGHImage(t1_vol, np.eye(4)),
                str(fs_mri / "orig_nu.mgz"),
            )
            nib.save(
                nib.MGHImage(seg_vol, np.eye(4)),
                str(fs_mri / "aparc.DKTatlas+aseg.deep.mgz"),
            )

            out_dir = tmp_path / "derivatives" / "brc_dmri"
            sub_dir = out_dir / "sub-01"
            resolver = BRCDMRIPathResolver(
                derivatives_dir=str(tmp_path / "derivatives")
            )
            cfg = BRCDMRIConfig(
                reg=True,
                struct_source="fastsurfer",
                tmp_dir=str(tmp_path / ".tmp"),
            )
            bridge = BRCDMRIStructuralBridge()
            rc = bridge.run_bridge(
                subject_dir=sub_dir,
                work_dir=tmp_path / "work",
                config=cfg,
                resolver=resolver,
                env={"FSLDIR": "/opt/fsl"},
                fastsurfer_subject_dir=fs_mri.parent,
            )
            self.assertEqual(rc, 0)
            anat_layout = resolver.get_brc_anat_layout(sub_dir)
            self.assertTrue(anat_layout["t1"].is_file())
            self.assertTrue(anat_layout["t1_unbiased_brain"].is_file())
            self.assertTrue(anat_layout["t1_wm_mask"].is_file())

            wm_arr = np.asarray(
                nib.load(str(anat_layout["t1_wm_mask"])).dataobj
            )
            # 2*2*2 (label 2) + 1 (label 41) = 9 WM voxels
            self.assertEqual(int(wm_arr.sum()), 9)
            brain_arr = np.asarray(
                nib.load(str(anat_layout["t1_unbiased_brain"])).dataobj
            )
            # 4*4*4 = 64 non-zero brain voxels * 100.0
            self.assertAlmostEqual(float(brain_arr.sum()), 6400.0)

            invoked_cmds = [
                call.args[0] for call in mock_subproc.call_args_list
            ]
            tools_called = [Path(c[0]).name for c in invoked_cmds]
            self.assertIn("fslreorient2std", tools_called)
            self.assertIn("flirt", tools_called)
            self.assertIn("convert_xfm", tools_called)
            self.assertIn("fnirt", tools_called)

    @patch("mindquad.workflow.scripts.brc_dmri_helper.subprocess.run")
    def test_synthseg_bridge_runs_mri_synthseg_and_links_sessions(
        self, mock_subproc: MagicMock
    ) -> None:
        """Verify SynthSeg bridge calls mri_synthseg --parc and links sessions.

        Parameters
        ------------
        mock_subproc: MagicMock
            Mocked subprocess.run function.

        Returns
        --------
            None: NoneType
                None return value.
        """
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            t1w_path = tmp_path / "bids" / "sub-01" / "anat" / "sub-01_T1w.nii.gz"
            t1w_path.parent.mkdir(parents=True, exist_ok=True)
            nib.save(
                nib.Nifti1Image(np.ones((6, 6, 6), dtype=np.float32), np.eye(4)),
                str(t1w_path),
            )

            def fake_run(cmd: list, env: dict, check: bool) -> MagicMock:
                """Simulate mri_synthseg creating resampled T1 and seg outputs.

                Parameters
                ------------
                cmd: list
                    Command token list.
                env: dict
                    Environment dict.
                check: bool
                    Subprocess check flag.

                Returns
                --------
                    MagicMock: mock completed process
                        Mocked subprocess result with returncode 0.
                """
                if cmd[0] == "mri_synthseg":
                    seg_out = Path(cmd[cmd.index("--o") + 1])
                    resamp_out = Path(cmd[cmd.index("--resample") + 1])
                    seg_data = np.zeros((6, 6, 6), dtype=np.int16)
                    seg_data[2:4, 2:4, 2:4] = 41
                    nib.save(
                        nib.Nifti1Image(seg_data, np.eye(4)), str(seg_out)
                    )
                    nib.save(
                        nib.Nifti1Image(
                            np.full((6, 6, 6), 50.0, dtype=np.float32),
                            np.eye(4),
                        ),
                        str(resamp_out),
                    )
                return MagicMock(returncode=0)

            mock_subproc.side_effect = fake_run

            out_dir = tmp_path / "derivatives" / "brc_dmri"
            sub_dir = out_dir / "sub-01"
            ses1 = BRCDMRISessionInput(
                session_label="ses-01",
                subject_output_dir=str(sub_dir / "ses-01"),
                input_images="/a.nii.gz",
                input_images_2="NONE",
                apply_topup="no",
                pe_dir=2,
                echospacing=0.0006,
                slspec="NONE",
            )
            resolver = BRCDMRIPathResolver(
                derivatives_dir=str(tmp_path / "derivatives")
            )
            cfg = BRCDMRIConfig(
                reg=True,
                struct_source="synthseg",
                synthseg_fast=True,
                threads=4,
                tmp_dir=str(tmp_path / ".tmp"),
            )
            bridge = BRCDMRIStructuralBridge()
            rc = bridge.run_bridge(
                subject_dir=sub_dir,
                work_dir=tmp_path / "work",
                config=cfg,
                resolver=resolver,
                env={"FSLDIR": "/opt/fsl"},
                t1w_path=t1w_path,
                sessions=[ses1],
            )
            self.assertEqual(rc, 0)
            first_cmd = mock_subproc.call_args_list[0].args[0]
            self.assertEqual(first_cmd[0], "mri_synthseg")
            self.assertIn("--parc", first_cmd)
            self.assertIn("--fast", first_cmd)
            self.assertIn("--cpu", first_cmd)
            ses_anat_link = sub_dir / "ses-01" / "analysis" / "anatMRI"
            self.assertTrue(ses_anat_link.is_symlink())


class TestBRCDMRIRunnerAndApp(unittest.TestCase):
    """Test cases for end-to-end mocked 3-stage runner and CLI app."""

    def _create_bids_subject(self, bids_dir: Path) -> None:
        """Create a minimal single-session BIDS subject with DWI scan.

        Parameters
        ------------
        bids_dir: Path
            Root BIDS directory path.

        Returns
        --------
            None: NoneType
                None return value.
        """
        dwi_dir = bids_dir / "sub-01" / "dwi"
        dwi_dir.mkdir(parents=True, exist_ok=True)
        img = nib.Nifti1Image(
            np.zeros((8, 8, 6, 4), dtype=np.float32), np.eye(4)
        )
        nib.save(img, str(dwi_dir / "sub-01_dir-AP_dwi.nii.gz"))
        (dwi_dir / "sub-01_dir-AP_dwi.bval").write_text(
            "0 1000 1000 1000\n", encoding="utf-8"
        )
        (dwi_dir / "sub-01_dir-AP_dwi.bvec").write_text(
            "0 1 0 0\n0 0 1 0\n0 0 0 1\n", encoding="utf-8"
        )
        (dwi_dir / "sub-01_dir-AP_dwi.json").write_text(
            json.dumps(
                {
                    "PhaseEncodingDirection": "j-",
                    "EffectiveEchoSpacing": 0.0007,
                }
            ),
            encoding="utf-8",
        )

    @patch("mindquad.workflow.scripts.brc_dmri_helper.subprocess.run")
    def test_three_stage_pipeline_execution(
        self, mock_subproc: MagicMock
    ) -> None:
        """Verify Part 1 -> Part 2 -> Part 3 create manifest, markers, report.

        Parameters
        ------------
        mock_subproc: MagicMock
            Mocked subprocess.run function.

        Returns
        --------
            None: NoneType
                None return value.
        """
        mock_subproc.return_value = MagicMock(returncode=0)

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            bids_dir = tmp_path / "bids"
            out_dir = tmp_path / "derivatives" / "brc_dmri"
            work_dir = tmp_path / "work" / "brc_dmri"
            brc_scripts = tmp_path / "brc" / "BRC_diffusion_pipeline" / "scripts"
            brc_scripts.mkdir(parents=True, exist_ok=True)
            self._create_bids_subject(bids_dir)

            manifest = out_dir / "sub-01" / ".brc_dmri_manifest.json"
            m1 = out_dir / "sub-01" / ".brc_dmri_part1_complete"
            m2 = out_dir / "sub-01" / ".brc_dmri_part2_complete"
            m3 = out_dir / "sub-01" / ".brc_dmri_complete"
            report = out_dir / "sub-01.html"

            app = BRCDMRIApp()
            common_args = [
                "--bids-dir",
                str(bids_dir),
                "--output-dir",
                str(out_dir),
                "--subject",
                "01",
                "--work-dir",
                str(work_dir),
                "--manifest",
                str(manifest),
                "--tmp-dir",
                str(tmp_path / ".tmp"),
                "--brc-dir",
                str(tmp_path / "brc"),
            ]

            rc1 = app.run_cli(
                ["--stage", "part1", "--marker", str(m1)] + common_args
            )
            self.assertEqual(rc1, 0)
            self.assertTrue(manifest.is_file())
            self.assertTrue(m1.is_file())

            rc2 = app.run_cli(
                ["--stage", "part2", "--marker", str(m2)] + common_args
            )
            self.assertEqual(rc2, 0)
            self.assertTrue(m2.is_file())

            rc3 = app.run_cli(
                [
                    "--stage",
                    "part3",
                    "--marker",
                    str(m3),
                    "--report",
                    str(report),
                ]
                + common_args
            )
            self.assertEqual(rc3, 0)
            self.assertTrue(m3.is_file())
            self.assertTrue(report.is_file())
            self.assertTrue(
                (
                    out_dir
                    / "sub-01"
                    / "analysis"
                    / "dMRI"
                    / "log"
                    / ".DIFF_SUCCESS"
                ).is_file()
            )
            self.assertEqual(mock_subproc.call_count, 3)

            m4 = out_dir / "sub-01" / ".brc_dmri_reg_complete"
            rc4 = app.run_cli(
                ["--stage", "part4", "--marker", str(m4), "--reg-dof", "6"]
                + common_args
            )
            self.assertEqual(rc4, 0)
            self.assertTrue(m4.is_file())
            self.assertEqual(mock_subproc.call_count, 4)
            part4_cmd = mock_subproc.call_args_list[3].args[0]
            self.assertTrue(part4_cmd[1].endswith("dMRI_preproc_part_4.sh"))
            self.assertIn("--doreg=yes", part4_cmd)

    @patch("mindquad.workflow.scripts.brc_dmri_helper.subprocess.run")
    def test_stage_failure_does_not_touch_marker(
        self, mock_subproc: MagicMock
    ) -> None:
        """Verify non-zero BRC exit code returns error without touching marker.

        Parameters
        ------------
        mock_subproc: MagicMock
            Mocked subprocess.run returning exit code 1.

        Returns
        --------
            None: NoneType
                None return value.
        """
        mock_subproc.return_value = MagicMock(returncode=1)
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_path = Path(tmp_str)
            bids_dir = tmp_path / "bids"
            out_dir = tmp_path / "derivatives" / "brc_dmri"
            self._create_bids_subject(bids_dir)

            manifest = out_dir / "sub-01" / ".brc_dmri_manifest.json"
            marker = out_dir / "sub-01" / ".brc_dmri_part1_complete"
            runner = BRCDMRIRunner()
            cfg = BRCDMRIConfig(
                tmp_dir=str(tmp_path / ".tmp"),
                brc_dir=str(tmp_path / "brc"),
            )
            rc = runner.run_stage(
                stage=BRCDMRIStage.PART1,
                bids_dir=bids_dir,
                output_dir=out_dir,
                subject="01",
                work_dir=tmp_path / "work",
                config=cfg,
                manifest_path=manifest,
                marker_path=marker,
            )
            self.assertEqual(rc, 1)
            self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
