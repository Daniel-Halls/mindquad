"""Snakemake rules for BRC diffusion MRI preprocessing and DTI fitting."""

import sys
from pathlib import Path


rule brc_dmri_part1:
    """Run BRC dMRI Part 1 (CPU): data copy, optional MP-PCA/unring, and topup."""
    input:
        bids_dataset=get_bids_dir() + "/dataset_description.json",
        bids_marker=get_bids_dir() + "/sub-{subject}/.bids_organized",
        mriqc_marker=lambda wildcards: (
            get_mriqc_dir() + f"/sub-{wildcards.subject}/.mriqc_complete"
            if is_pipeline_enabled("mriqc")
            else []
        ),
    output:
        marker=get_brc_dmri_dir() + "/sub-{subject}/.brc_dmri_part1_complete",
        manifest=get_brc_dmri_dir() + "/sub-{subject}/.brc_dmri_manifest.json",
    params:
        python_bin=sys.executable,
        env_cmd=get_tool_env_cmd("brc_dmri"),
        scripts_dir=get_scripts_dir(),
        bids_dir=get_bids_dir(),
        out_dir=get_brc_dmri_dir(),
        subject="{subject}",
        work_dir=lambda wildcards: str(
            Path(get_work_dir()) / "brc_dmri" / f"sub-{wildcards.subject}"
        ),
        tmp_dir=get_tmp_dir(),
        echospacing=get_brc_dmri_echospacing(),
        pe_dir=get_brc_dmri_pe_dir(),
        p_im=get_brc_dmri_p_im(),
        b0dist=get_brc_dmri_b0dist(),
        b0maxbval=get_brc_dmri_b0maxbval(),
        mppca=get_brc_dmri_mppca(),
        unring=get_brc_dmri_unring(),
        qc=get_brc_dmri_qc(),
        hires=get_brc_dmri_hires(),
        use_topup=get_brc_dmri_use_topup(),
        brc_dir=get_brc_dmri_brc_dir(),
    threads: get_brc_dmri_threads()
    shell:
        """
        {params.env_cmd}
        {params.python_bin} "{params.scripts_dir}"/brc_dmri_helper.py \
            --stage part1 \
            --bids-dir "{params.bids_dir}" \
            --output-dir "{params.out_dir}" \
            --subject "{params.subject}" \
            --work-dir "{params.work_dir}" \
            --manifest "{output.manifest}" \
            --marker "{output.marker}" \
            --threads {threads} \
            --echospacing "{params.echospacing}" \
            --pe-dir "{params.pe_dir}" \
            --p-im {params.p_im} \
            --b0dist {params.b0dist} \
            --b0maxbval {params.b0maxbval} \
            --mppca "{params.mppca}" \
            --unring "{params.unring}" \
            --qc "{params.qc}" \
            --hires "{params.hires}" \
            --use-topup "{params.use_topup}" \
            --tmp-dir "{params.tmp_dir}" \
            --brc-dir "{params.brc_dir}"
        """


rule brc_dmri_part2:
    """Run BRC dMRI Part 2 (GPU): eddy current/motion correction and eddy_quad QC."""
    input:
        part1_marker=get_brc_dmri_dir() + "/sub-{subject}/.brc_dmri_part1_complete",
        manifest=get_brc_dmri_dir() + "/sub-{subject}/.brc_dmri_manifest.json",
    output:
        marker=get_brc_dmri_dir() + "/sub-{subject}/.brc_dmri_part2_complete",
    params:
        python_bin=sys.executable,
        env_cmd=get_tool_env_cmd("brc_dmri"),
        scripts_dir=get_scripts_dir(),
        bids_dir=get_bids_dir(),
        out_dir=get_brc_dmri_dir(),
        subject="{subject}",
        work_dir=lambda wildcards: str(
            Path(get_work_dir()) / "brc_dmri" / f"sub-{wildcards.subject}"
        ),
        tmp_dir=get_tmp_dir(),
        qc=get_brc_dmri_qc(),
        slice2vol=get_brc_dmri_slice2vol(),
        movebysusceptibility=get_brc_dmri_movebysusceptibility(),
        hires=get_brc_dmri_hires(),
        brc_dir=get_brc_dmri_brc_dir(),
    threads: get_brc_dmri_threads()
    shell:
        """
        {params.env_cmd}
        {params.python_bin} "{params.scripts_dir}"/brc_dmri_helper.py \
            --stage part2 \
            --bids-dir "{params.bids_dir}" \
            --output-dir "{params.out_dir}" \
            --subject "{params.subject}" \
            --work-dir "{params.work_dir}" \
            --manifest "{input.manifest}" \
            --marker "{output.marker}" \
            --threads {threads} \
            --qc "{params.qc}" \
            --slice2vol "{params.slice2vol}" \
            --movebysusceptibility "{params.movebysusceptibility}" \
            --hires "{params.hires}" \
            --tmp-dir "{params.tmp_dir}" \
            --brc-dir "{params.brc_dir}"
        """


rule brc_dmri_part3:
    """Run BRC dMRI Part 3 (CPU): eddy post-processing and DTI fitting."""
    input:
        part2_marker=get_brc_dmri_dir() + "/sub-{subject}/.brc_dmri_part2_complete",
        manifest=get_brc_dmri_dir() + "/sub-{subject}/.brc_dmri_manifest.json",
    output:
        marker=get_brc_dmri_dir() + "/sub-{subject}/.brc_dmri_complete",
        report=get_brc_dmri_dir() + "/sub-{subject}.html",
    params:
        python_bin=sys.executable,
        env_cmd=get_tool_env_cmd("brc_dmri"),
        scripts_dir=get_scripts_dir(),
        bids_dir=get_bids_dir(),
        out_dir=get_brc_dmri_dir(),
        subject="{subject}",
        work_dir=lambda wildcards: str(
            Path(get_work_dir()) / "brc_dmri" / f"sub-{wildcards.subject}"
        ),
        tmp_dir=get_tmp_dir(),
        cm_flag=get_brc_dmri_cm_flag(),
        b0maxbval=get_brc_dmri_b0maxbval(),
        dtimaxshell=get_brc_dmri_dtimaxshell(),
        hires=get_brc_dmri_hires(),
        brc_dir=get_brc_dmri_brc_dir(),
    threads: get_brc_dmri_threads()
    shell:
        """
        {params.env_cmd}
        {params.python_bin} "{params.scripts_dir}"/brc_dmri_helper.py \
            --stage part3 \
            --bids-dir "{params.bids_dir}" \
            --output-dir "{params.out_dir}" \
            --subject "{params.subject}" \
            --work-dir "{params.work_dir}" \
            --manifest "{input.manifest}" \
            --marker "{output.marker}" \
            --report "{output.report}" \
            --threads {threads} \
            --cm-flag {params.cm_flag} \
            --b0maxbval {params.b0maxbval} \
            --dtimaxshell {params.dtimaxshell} \
            --hires "{params.hires}" \
            --tmp-dir "{params.tmp_dir}" \
            --brc-dir "{params.brc_dir}"
        """


rule brc_dmri_struct_bridge:
    """Populate BRC analysis/anatMRI/T1/ from FastSurfer or SynthSeg + FSL warps."""
    input:
        bids_marker=get_bids_dir() + "/sub-{subject}/.bids_organized",
        fastsurfer_marker=lambda wildcards: (
            get_fastsurfer_dir() + f"/sub-{wildcards.subject}/.fastsurfer_complete"
            if get_brc_dmri_struct_source() == "fastsurfer"
            and is_pipeline_enabled("fastsurfer")
            else []
        ),
    output:
        marker=get_brc_dmri_dir() + "/sub-{subject}/.brc_dmri_struct_bridge_complete",
    params:
        python_bin=sys.executable,
        env_cmd=get_tool_env_cmd("brc_dmri"),
        synthseg_env_cmd=get_brc_dmri_synthseg_env_cmd(),
        scripts_dir=get_scripts_dir(),
        bids_dir=get_bids_dir(),
        out_dir=get_brc_dmri_dir(),
        subject="{subject}",
        work_dir=lambda wildcards: str(
            Path(get_work_dir()) / "brc_dmri" / f"sub-{wildcards.subject}"
        ),
        tmp_dir=get_tmp_dir(),
        struct_source=get_brc_dmri_struct_source(),
        synthseg_fast=get_brc_dmri_synthseg_fast(),
        t1w=get_t1w_image,
        fastsurfer_dir=lambda wildcards: str(
            Path(get_fastsurfer_dir()) / f"sub-{wildcards.subject}"
        ),
        brc_dir=get_brc_dmri_brc_dir(),
    threads: get_brc_dmri_threads()
    shell:
        """
        {params.env_cmd}
        {params.synthseg_env_cmd}
        {params.python_bin} "{params.scripts_dir}"/brc_dmri_helper.py \
            --stage struct_bridge \
            --bids-dir "{params.bids_dir}" \
            --output-dir "{params.out_dir}" \
            --subject "{params.subject}" \
            --work-dir "{params.work_dir}" \
            --marker "{output.marker}" \
            --threads {threads} \
            --struct-source "{params.struct_source}" \
            --synthseg-fast "{params.synthseg_fast}" \
            --t1 "{params.t1w}" \
            --fastsurfer-dir "{params.fastsurfer_dir}" \
            --tmp-dir "{params.tmp_dir}" \
            --brc-dir "{params.brc_dir}"
        """


rule brc_dmri_part4:
    """Run BRC dMRI Part 4 (CPU): diffusion-to-T1w BBR and MNI152 registration."""
    input:
        part3_marker=get_brc_dmri_dir() + "/sub-{subject}/.brc_dmri_complete",
        bridge_marker=(
            get_brc_dmri_dir() + "/sub-{subject}/.brc_dmri_struct_bridge_complete"
        ),
        manifest=get_brc_dmri_dir() + "/sub-{subject}/.brc_dmri_manifest.json",
    output:
        marker=get_brc_dmri_dir() + "/sub-{subject}/.brc_dmri_reg_complete",
    params:
        python_bin=sys.executable,
        env_cmd=get_tool_env_cmd("brc_dmri"),
        scripts_dir=get_scripts_dir(),
        bids_dir=get_bids_dir(),
        out_dir=get_brc_dmri_dir(),
        subject="{subject}",
        work_dir=lambda wildcards: str(
            Path(get_work_dir()) / "brc_dmri" / f"sub-{wildcards.subject}"
        ),
        tmp_dir=get_tmp_dir(),
        reg_dof=get_brc_dmri_reg_dof(),
        brc_dir=get_brc_dmri_brc_dir(),
    threads: get_brc_dmri_threads()
    shell:
        """
        {params.env_cmd}
        {params.python_bin} "{params.scripts_dir}"/brc_dmri_helper.py \
            --stage part4 \
            --bids-dir "{params.bids_dir}" \
            --output-dir "{params.out_dir}" \
            --subject "{params.subject}" \
            --work-dir "{params.work_dir}" \
            --manifest "{input.manifest}" \
            --marker "{output.marker}" \
            --threads {threads} \
            --reg-dof {params.reg_dof} \
            --tmp-dir "{params.tmp_dir}" \
            --brc-dir "{params.brc_dir}"
        """
