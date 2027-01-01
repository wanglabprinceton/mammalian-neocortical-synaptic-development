#!/usr/bin/env python3
"""
---
title: "Sensitivity to age-dependent tissue shrinkage"
author: "Esra Sefik"
date: "2026-12-30"
language: python
---

## Purpose

Our primary normalization assumes tissue shrinkage acts as an age-invariant
multiplicative scale factor within each dataset. This sensitivity analysis
tests the influence of age-dependent tissue shrinkage in humans using
published volumetric estimates (Huttenlocher & de Courten, 1987;
Huttenlocher & Dabholkar, 1997). We adjust 530 eligible observations through
7 months postnatally (including prenatal observations) relative to mature tissue,
assuming isotropic shrinkage for areal and linear density measurements,
and repeat alignment and human analyses with the original model specifications
and 50,000 simulations.

## Required inputs

- Data/source/data_aggr8.csv
- Data/GMV/BrainChart_GMV.csv
- Code notebooks 03, 04, 06 and 07 and their completed primary analysis outputs.

## Generated outputs

The Sensitivity_human_shrinkage directory contains adjusted observations,
alignment QC, GAM results, comparison tables and the adjustment figure.
An existing run is never overwritten by a new run. The original data and
primary results remain unchanged.

## Running this script

From the repository root, after running the primary analyses:
    python3 Code/09_human_shrinkage_sensitivity.py --project .

Requires Python 3.9+, Rscript, the original R packages and Pandoc.
Optional numpy and matplotlib generate the adjustment figure.
Use --prepare-only to validate inputs without fitting; use
--resume Sensitivity_human_shrinkage to continue a prepared run.
Move or archive an existing output directory before starting a fresh run.
Review QC and convergence diagnostics.
"""
import argparse, csv, hashlib, json, math, os, re, shutil, subprocess, sys, platform
from collections import Counter
from pathlib import Path

SOURCE=Path("Data/source/data_aggr8.csv")
GMV=Path("Data/GMV/BrainChart_GMV.csv")
DERIVED=Path("Data/derived")
ALIGN=DERIVED/"normative_alignment"
ALIGNED=ALIGN/"BySpecies_mmnorm.csv"
ANCHOR_QC=ALIGN/"empirical_zero_anchor_QC/empirical_zero_anchor_QC_all.csv"
QC=ALIGN/"df_after_residual_QC_filtering.csv"
LAND=DERIVED/"normative_landmarks"
SYN=DERIVED/"human_synapse_number"
REG=DERIVED/"normative_regional_analyses"
SCRIPTS={"03":"03_normative_trajectory_alignment_and_normalization.Rmd",
         "04":"04_normative_trajectory_developmental_landmarks.Rmd",
         "06":"06_human_neocortical_synapse_number.Rmd",
         "07":"07_normative_trajectory_regional_analyses.Rmd"}
SCENARIOS=("shrinkage_adjusted",)
RUN_DIRECTORY="Sensitivity_human_shrinkage"
RUNNER_VERSION="1.0"
STAGES=("03","04","06","07","rise")
EXPECTED=(15161,205,859,11)
CUT=280+365*7/12
ANCHORS=((196.,.50),(280+365*2/12,.45),(280+365*4/12,.42),(CUT,.37))
MATURE=.35
# Exact study, outcome, microscope, staining and early dataset mapping.
# Values are the counts eligible through age seven months, not all ages.
EM={
21:({91},"synapses_per_1mm3","electron_microscopy","ethanolic_phosphotungstic_acid",5,1.),
24:(set(range(97,109)),"synapses_per_1mm3","electron_microscopy","ethanolic_phosphotungstic_acid",72,1.),
25:({109},"synapses_per_1mm3","electron_microscopy","ethanolic_phosphotungstic_acid",4,1.),
26:(set(range(110,115)),"synapses_per_1mm3","electron_microscopy","ethanolic_phosphotungstic_acid",44,1.),
27:({115,116,117},"synapses_per_1mm3","electron_microscopy","osmium_tetroxide_+_uranyl_acetate",33,1.),
208:({808},"synapses_per_1mm2","electron_microscopy","uranyl_acetate_+_lead_citrate",6,2/3),
}
SPINES={}
for sid,ids,stain,count in [
(13,{58,61,64,67,70},"golgi",166),
(14,{72,73,74,75},"golgi",117),
(15,{76},"golgi-cox",3),
(20,{90},"golgi",6),
(22,{92,93,94,95},"golgi_rapid",16),
(23,{96},"golgi_rapid",30),
(28,set(range(118,124)),"golgi_rapid",18),
(187,{751,752},"golgi-cox",10)]:
    SPINES[sid]=(ids,"spines_per_10um_of_dendrite","light_microscopy",stain,count,1/3)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()
def read(p):
    with p.open(newline="",encoding="utf-8-sig") as f:
        r=csv.DictReader(f)
        return r.fieldnames,list(r)
def write(p, fields, rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def copy(src,dst):
    if not src.is_file(): raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)
    if sha(src)!=sha(dst): raise RuntimeError("Copy verification failed: "+str(src))
def jsonwrite(p,obj):
    p.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
def shape(rows):
    return len(rows),len({r['study_id'] for r in rows}),len({r['dataset_id'] for r in rows}),len({r['species_short'] for r in rows})
def shrink(age):
    if age>CUT: return MATURE
    if age<=ANCHORS[0][0]: return ANCHORS[0][1]
    for (a,s),(b,t) in zip(ANCHORS,ANCHORS[1:]):
        if age<=b: return s+(t-s)*(age-a)/(b-a)
    raise AssertionError(age)
def transform(rows, scenario="shrinkage_adjusted", agefield="conceptional_age_in_days"):
    if scenario != "shrinkage_adjusted":
        raise ValueError("Only the full published sensitivity scenario is supported.")
    mapping={**EM,**SPINES}
    # Validate the audited early prenatal volumetric datasets, whose ages
    # precede the earliest empirical shrinkage estimate.
    z=[r for r in rows if r["species_short"]=="human"
       and r["group_stand"]=="typical_development" and r["study_id"]=="27"]
    if Counter(int(r["dataset_id"]) for r in z)!=Counter({115:13,116:11,117:9}) or any(
        not (84<=float(r[agefield])<=168) or r["outcome_measure_stand"]!="synapses_per_1mm3"
        or not math.isfinite(float(r["outcome_value_stand"])) or float(r["outcome_value_stand"])<=0
        or "zecevic" not in r["study"].lower() for r in z):
        raise RuntimeError("Unexpected Zecevic observation mapping, density or age range.")
    audit=[]; newrows=[]; counts=Counter(); datasets={}
    for r in rows:
        n=r.copy()
        sid=int(r["study_id"])
        if r["species_short"]=="human" and r["group_stand"]=="typical_development" and sid in mapping:
            ids,metric,micro,stain,expected,power=mapping[sid]
            age=float(r[agefield])
            if not math.isfinite(age) or age<=0: raise RuntimeError("Invalid age")
            if age<=CUT and r["outcome_measure_stand"]==metric:
                if int(r["dataset_id"]) not in ids or r["microscope_stand"]!=micro or r["staining_stand"]!=stain:
                    raise RuntimeError("Unexpected study/protocol/dataset mapping: "+str(r))
                original=float(r["outcome_value_stand"])
                if not math.isfinite(original) or original<0: raise RuntimeError("Invalid density")
                s=shrink(age); factor=((1-s)/(1-MATURE))**power
                adjusted=original*factor
                if adjusted!=original: n["outcome_value_stand"]=format(adjusted,".17g")
                counts[sid]+=1; datasets.setdefault(sid,set()).add(int(r["dataset_id"]))
                audit.append({"id":r["id"],"study_id":sid,"study":r["study"],"dataset_id":r["dataset_id"],
                    "brainregion_stand":r["brainregion_stand"],"metric":metric,"staining":stain,
                    "conceptional_age_in_days":age,"postnatal_age_days":age-280,
                    "reference_bulk_volume_shrinkage":MATURE,"hypothetical_bulk_volume_shrinkage":s,
                    "dimensional_exponent":power,"relative_factor":factor,"original":original,
                    "sensitivity":adjusted,"changed":n["outcome_value_stand"]!=r["outcome_value_stand"]})
        newrows.append(n)
    if counts!=Counter({sid:v[4] for sid,v in mapping.items()}) or any(datasets.get(sid)!=v[0] for sid,v in mapping.items()):
        raise RuntimeError(f"Early observation or dataset mapping differs from audited snapshot: {counts}; {datasets}")
    changed_ids={str(a["id"]) for a in audit if a["changed"]}
    if len(audit)!=530 or len(changed_ids)!=524 or len({r["id"] for r in rows})!=len(rows):
        raise RuntimeError("Expected exactly 530 eligible and 524 changed unique observations.")
    za=[a for a in audit if a["study_id"]==27]
    if len(za)!=33 or any(a["relative_factor"]!=(1-.50)/(1-.35) or not a["changed"] for a in za):
        raise RuntimeError("Zecevic constant scaling check failed.")
    for r,n in zip(rows,newrows):
        if r!=n and (r["id"] not in changed_ids or any(r[k]!=n[k] for k in r if k!="outcome_value_stand")):
            raise RuntimeError("Unexpected change outside eligible standardized density values.")
    return newrows,audit

# Use audited original Rmd chunks, not a new approximation to the models.
def chunks(s):
    return [m.group(1) for m in re.finditer(r'^```\{r[^\n]*\}\s*\n(.*?)^```[ \t]*$',s,re.M|re.S)]
def once(s,a,b):
    if s.count(a)!=1: raise RuntimeError(f"Unrecognized notebook version: expected exactly once: {a[:100]!r}")
    return s.replace(a,b,1)
def slice_between(s,a,b):
    if s.count(a)!=1 or s.count(b)!=1 or s.index(a)>=s.index(b): raise RuntimeError("Notebook sections differ: "+a)
    return s[:s.index(a)]+s[s.index(b):]
def full_alignment_guard(s):
    return once(s,"nrow(df) == 13923L", 'nrow(df) == as.integer(Sys.getenv("SHRINK_ALIGNED_ROWS"))')
def patch04(text):
    c={i+1:v for i,v in enumerate(chunks(text))}
    if len(c)!=40: raise RuntimeError(f"Expected 40 chunks in 04, got {len(c)}")
    checks={6:"species_gam_fits <- list()",10:"# 4. Primary gestational scaling relation",
            14:"Supplementary macaque primary-peak illustration",15:"ONSET_SPECIES_ORDER <- c(",
            24:"# Maximum pre-peak rise rate and timing",25:"N_RISE_SIM <- 50000L",
            27:"# Half-maximal density and post-peak decline landmarks",32:"Table_S16_final",33:"Table_postpeak_last25_last40",34:"Figure2_plot_data.rds"}
    for i,k in checks.items():
        if k not in c[i]: raise RuntimeError(f"Unexpected section in 04 chunk {i}: {k}")
    c[3]=full_alignment_guard(c[3])
    # Check full alignment first, then restrict model fitting and downstream estimates to human.
    c[4]='df <- df[df$species_short == "human", , drop=FALSE]\nstopifnot(nrow(df)>0L, all(df$gestational_period_in_days == 280))\n'+c[4]
    c[7]=once(c[7],"nrow(trajectory_qc) == 10","nrow(trajectory_qc) == 1L")
    c[9]=once(c[9],"nrow(table_s7_unconstrained_raw) == 10","nrow(table_s7_unconstrained_raw) == 1L")
    c[10]=slice_between(c[10],"# 4. Primary gestational scaling relation","# 7. Save final peak, scaling, and QC outputs")
    c[10]=c[10][:c[10].index("write.csv(\n  peak_scaling_summary,")]
    # Onset: retain all definitions and all human simulations. Remove nonhuman-only QC.
    c[15]=re.sub(r'ONSET_SPECIES_ORDER <- c\(\s*"human",.*?"mouse"\)', 'ONSET_SPECIES_ORDER <- c("human")',c[15],count=1,flags=re.S)
    if 'ONSET_SPECIES_ORDER <- c("human")' not in c[15]: raise RuntimeError("Onset species list did not match")
    c[15]=c[15][:c[15].index("# Onset point-estimate QC established during development: chimpanzee")]
    # Preserve original individual decline-rate estimates; cross-species summaries are not meaningful for one species.
    c[31]=slice_between(c[31],"write.csv(\n  halfmax_scaling_summary,","# Retain primary conditional draws")
    c[33]=c[33][:c[33].index("# Exploratory allometry:")]
    c[34]=once(c[34],"length(species_gam_fits) == 10","length(species_gam_fits) == 1L")
    c[34]=once(c[34],"nrow(fig2_scale_summary) == 10L","nrow(fig2_scale_summary) == 1L")
    c[13]+='\nwrite.csv(omnibus_results,file.path(landmark_run_dir,"Human_omnibus_GAM_comparison.csv"),row.names=FALSE)\n'
    c[25]=once(c[25],"for (i in seq_len(n_sim)) {",'for (i in seq_len(n_sim)) {\n    if (i %% 1000L == 0L || i == 1L) {message("Human maximum-rise simulation ",i," / ",n_sim); flush.console()}')
    # Max-rise does not feed the remaining landmark calculations: run that long
    # computation separately, loading the saved core state.
    core=[1,2,3,4,5,6,7,8,9,10,11,12,13,15,16,17,18,19,20,27,28,31,32,33,34,40]
    rise=[1,24,25]
    return {i:c[i] for i in core},{i:c[i] for i in rise}
def patch07(text):
    c={i+1:v for i,v in enumerate(chunks(text))}
    if len(c)!=17: raise RuntimeError(f"Expected 17 chunks in 07, got {len(c)}")
    c[1]=full_alignment_guard(c[1])
    c[1]=once(c[1],'species_order <- c("human", "chimpanzee", "macaque", "marmoset", "rat", "mouse")',
        'df <- df[df$species_short == "human", , drop=FALSE]\nstopifnot(nrow(df)>0L)\nspecies_order <- c("human")')
    c[4]=once(c[4],"length(j_fit_list) == 18L","length(j_fit_list) == 3L")
    c[10]=once(c[10],"nrow(regional_summary)==18L","nrow(regional_summary)==3L")
    c[12]+='\nwrite_table(j_rank_distributions,"Human_regional_peak_rank_distributions.csv")\n'
    return {i:c[i] for i in range(1,13)}
# Stage-level R driver. The completed core workspace is saved for rise;
# subsequent invocations must not silently overwrite failed stages.
HARNESS=r'''
local({
a <- commandArgs(trailingOnly=TRUE)
branch <- normalizePath(a[1]); stage <- a[2]
setwd(branch)
code_dir <- file.path(branch,"human_chunks",stage)
files <- list.files(code_dir,pattern="[.]R$",full.names=TRUE)
stopifnot(length(files)>0L)
if (stage=="rise") {
  state <- file.path(branch,"logs","04_core_state.RData")
  stopifnot(file.exists(state))
  load(state,envir=.GlobalEnv)
}
# All notebooks resolve paths using their unchanged Code/ original filename.
pdf(file.path(branch,"logs",paste0(stage,"_diagnostic_plots.pdf")),width=9,height=6)
for (f in files) {
  message("START ",stage," / ",basename(f)," @ ",format(Sys.time()))
  flush.console()
  sys.source(f,envir=.GlobalEnv,keep.source=TRUE)
  message("DONE  ",stage," / ",basename(f)," @ ",format(Sys.time()))
  flush.console()
  if (stage=="04" && basename(f) %in% c("11.R","20.R","28.R")) {
    save.image(file=file.path(branch,"logs","04_recovery_state.RData"),compress=TRUE)
    writeLines(basename(f),file.path(branch,"logs","04_recovery_checkpoint.txt"))
  }
}
if (stage=="04") {
  # Persist fitted model, lower-reference logic, onset, and supporting objects
  # for maximum pre-peak rise. This is not a new fit.
  save.image(file=file.path(branch,"logs","04_core_state.RData"),compress=TRUE)
}
if (dev.cur()>1L) dev.off()
})
'''
# Stage tables needed to regard the run as valid; all other human-compatible
# small CSVs are also collated, never just these headline tables.
REQUIRED_TABLES={
"04":[LAND/x for x in ["Primary_developmental_peak_estimates.csv",
"Primary_peak_timing_uncertainty_CONDITIONAL_summary.csv","Onset_reporting_table.csv",
"Halfmax_20pct_40pct_reporting_table.csv","Table_S16_reporting.csv",
"Table_postpeak_last25_last40.csv","human_gam_bundle.rds","Figure2_plot_data.rds"]]+[Path("logs/04_core_state.RData")],
"06":[SYN/x for x in ["Table_S19_synapse_number_estimates.csv","Figure3_adult_20_60_and_60_80_summary.csv"]],
"07":[REG/x for x in ["Table_S21_regional_peak_timing.csv","Table_S22A_within_species_contrasts_joint_adjustment.csv",
"Table_S22B_regional_ordering_joint_adjustment.csv","Sensitivity_human_basis_peaks.csv",
"Sensitivity_human_PFC_only_basis_peaks.csv","Human_regional_peak_rank_distributions.csv"]],
"rise":[LAND/"Maximum_prepeak_rise_uncertainty_summary.csv"]
}

def save_chunks(branch,stage,c):
    folder=branch/"human_chunks"/stage; folder.mkdir(parents=True,exist_ok=True)
    for i,s in c.items(): (folder/f"{i:02}.R").write_text(s,encoding="utf-8")
def check_original(project,root):
    m=json.loads((root/"manifest.json").read_text())
    if m["project"]!=str(project): raise RuntimeError("Project mismatch.")
    for f,h in m["primary_sha256"].items():
        if not (project/f).is_file() or sha(project/f)!=h:
            raise RuntimeError("Primary file changed since preparation: "+f)
def check_branch(root,branch):
    m=json.loads((root/"manifest.json").read_text())
    for f,h in m["scenario_sha256"][branch.name].items():
        if not (branch/f).is_file() or sha(branch/f)!=h:
            raise RuntimeError("Scenario input/code changed since preparation: "+str(branch/f))

def parse_r(rscript,root):
    paths=[str(p) for b in SCENARIOS for p in (root/b/"human_chunks").rglob("*.R")]
    paths += [str(root/b/"run_chunks.R") for b in SCENARIOS]
    # Parse all adapted R code without evaluating the notebooks.
    subprocess.run([rscript,"--vanilla","-e",
        'for (p in commandArgs(TRUE)) {parse(file=p);}; cat("Adapted R code syntax verified.\\n")',*paths],check=True)

def prepare(project,rscript):
    root=project/RUN_DIRECTORY
    if root.exists() or root.is_symlink():
        raise RuntimeError(f"Output directory already exists: {root}. Use --resume {RUN_DIRECTORY} to continue a compatible run, or move the existing directory before starting a new run.")
    fields,rows=read(project/SOURCE)
    if shape(rows)!=EXPECTED or "conceptional_age_in_days" not in fields:
        raise RuntimeError(f"Wrong finalized source snapshot: {shape(rows)} expected {EXPECTED}.")
    if "conceptual_age_in_days" in fields: raise RuntimeError("Older source schema")
    files=[SOURCE,GMV]+[Path("Code")/s for s in SCRIPTS.values()]
    # Protect baseline analysis tables and alignment inputs as well as source.
    protected=files+[ALIGNED,ANCHOR_QC,QC,LAND/"Figure2_plot_data.rds"]
    for sub in (LAND,SYN,REG):
        protected.extend(x.relative_to(project) for x in (project/sub).glob("*.csv"))
    for f in protected:
        if not (project/f).is_file(): raise FileNotFoundError(project/f)
    core,rise=patch04((project/"Code"/SCRIPTS["04"]).read_text(encoding="utf-8"))
    regional=patch07((project/"Code"/SCRIPTS["07"]).read_text(encoding="utf-8"))
    c06=chunks((project/"Code"/SCRIPTS["06"]).read_text(encoding="utf-8"))
    if len(c06)!=7 or not any("Table_S19_synapse_number_estimates.csv" in s for s in c06):
        raise RuntimeError("Unexpected stage 06 version.")
    alternatives={s:transform(rows,s) for s in SCENARIOS}
    try:
        root.mkdir()
    except FileExistsError as e:
        raise RuntimeError(f"Output directory already exists: {root}. Existing results were not overwritten.") from e
    print("New isolated folder:",root,flush=True)
    fingerprints={str(f):sha(project/f) for f in protected}
    branch_fingerprints={}
    for name,(adjusted,audit) in alternatives.items():
        b=root/name; b.mkdir(); (b/".here").touch(); (b/"logs").mkdir(); (b/"reports").mkdir()
        for f in files[1:]: copy(project/f,b/f)
        write(b/SOURCE,fields,adjusted)
        if read(b/SOURCE)!=(fields,adjusted): raise RuntimeError("Source round-trip mismatch")
        write(b/"shrinkage_row_audit.csv",list(audit[0]),audit)
        summary=[]
        for sid,n in Counter(a["study_id"] for a in audit).items():
            ar=[a for a in audit if a["study_id"]==sid]
            summary.append({"study_id":sid,"study":ar[0]["study"],"metric":ar[0]["metric"],
                            "eligible":n,"changed":sum(a["changed"] for a in ar),
                            "min_factor":min(a["relative_factor"] for a in ar),"max_factor":max(a["relative_factor"] for a in ar)})
        write(b/"shrinkage_study_audit.csv",list(summary[0]),summary)
        save_chunks(b,"04",core); save_chunks(b,"rise",rise); save_chunks(b,"06",dict(enumerate(c06,1))); save_chunks(b,"07",regional)
        (b/"run_chunks.R").write_text(HARNESS,encoding="utf-8")
        pfiles=[b/f for f in files]+[b/"run_chunks.R",*list((b/"human_chunks").rglob("*.R"))]
        branch_fingerprints[name]={str(f.relative_to(b)):sha(f) for f in pfiles}
        print(f"{name}: {len(audit)} eligible; {sum(a['changed'] for a in audit)} changed.",flush=True)
    jsonwrite(root/"manifest.json",{"project":str(project),"runner_version":RUNNER_VERSION,"runner_sha256":sha(Path(__file__)),
        "python":sys.version,"platform":platform.platform(),"primary_sha256":fingerprints,"scenario_sha256":branch_fingerprints,
        "anchors_conceptional_days_bulk_volume_shrinkage":ANCHORS,"mature_reference":MATURE,
        "cutoff_postnatal_days":CUT-280,
        "formula":"value * ((1 - shrinkage(age)) / (1 - 0.35))^exponent, volume=1, area=2/3, length=1/3; after cutoff unchanged",
        "scope":"Stage 03 preserves all-species global calibration; stages 04/06/07/rise fit only humans. Same 50,000 simulation counts. Rise split into separate stage. No cross-species allometry or main-figure assembly.",
        "nonhuman_rows":"No source values changed. Nonhuman dataset-level splines rerun only as needed for original global alignment calibration; no nonhuman population models refit.",
        "uncertainty":"Hypothetical sensitivity scenario, not validated age-specific Golgi or Liu correction. Same per-analysis seed and counts; human-only stochastic streams may differ from primary all-species seed stream.",
        "eligible_observations":530,"numerically_modified":524,"zero_valued_unchanged":6,
        "source_scope":"Other observations outside the audited study/metric/age scope are unchanged."})
    check_original(project,root)
    parse_r(rscript,root)
    subprocess.run([rscript,"--vanilla","-e",
        'p <- c("rmarkdown","knitr","here","dplyr","ggplot2","mgcv","scam","MASS","npreg","Rmisc","tidyr","purrr","tibble","scales","cowplot","ggpubr","ggrepel","gridExtra","magick","pdftools","patchwork"); missing <- p[!vapply(p,requireNamespace,logical(1),quietly=TRUE)]; if(length(missing)) stop(paste(missing,collapse=", ")); stopifnot(rmarkdown::pandoc_available()); cat("R packages and Pandoc verified.\\n")'],check=True)
    with (root/"R_session_info.txt").open("x",encoding="utf-8") as f:
        subprocess.run([rscript,"--vanilla","-e",
            'cat(R.version.string,"\\n"); print(sessionInfo()); print(installed.packages()[,c("Package","Version")],quote=FALSE)'],
            stdout=f,stderr=subprocess.STDOUT,check=True)
    (root/"preflight.complete").touch()
    return root

def align_stats(project,root):
    # Compare the actual retained dataset-age multiset, including duplicates.
    # Nonhuman counts can change only if a full alignment guardrail changes
    # the calibration; the source itself is identical.
    _,primary=read(project/ALIGNED)
    pk=Counter((r["dataset_id"],r["conceptional_age_in_days"]) for r in primary if r["species_short"]=="human")
    rows=[]
    membership_ok=True
    for label,b in [("primary",project)]+[(s,root/s) for s in SCENARIOS]:
        if not (b/ALIGNED).is_file(): continue
        _,data=read(b/ALIGNED)
        h=[r for r in data if r["species_short"]=="human"]
        hk=Counter((r["dataset_id"],r["conceptional_age_in_days"]) for r in h)
        rows.append({"scenario":label,"all_aligned_rows":len(data),"all_datasets":len({r["dataset_id"] for r in data}),
                     "all_species":len({r["species_short"] for r in data}),"human_rows":len(h),
                     "human_datasets":len({r["dataset_id"] for r in h}),
                     "human_dataset_age_keys_removed":sum((pk-hk).values()),
                     "human_dataset_age_keys_added":sum((hk-pk).values())})
        if label!="primary":
            dset={r["dataset_id"] for r in data}
            if (dset!={r["dataset_id"] for r in primary} or len({r["species_short"] for r in data})!=10
                or len(data)!=13923 or len(h)!=1274 or len({r["dataset_id"] for r in h})!=75 or pk!=hk):
                membership_ok=False
            diffs=[]
            for key in sorted(set(pk)|set(hk)):
                if pk[key]!=hk[key]: diffs.append({"dataset_id":key[0],"conceptional_age_in_days":key[1],"primary_count":pk[key],"scenario_count":hk[key]})
            write(b/"human_QC_membership_differences.csv",["dataset_id","conceptional_age_in_days","primary_count","scenario_count"],diffs)
    write(root/"alignment_counts.csv",list(rows[0]),rows)
    if not membership_ok:
        raise RuntimeError("Aligned support differs from the published run; review alignment_counts.csv and human_QC_membership_differences.csv before fitting.")

def human_filter(fields,rows):
    for col in ("species_short","species","species_f","Species","species_display"):
        if col in fields: return [r for r in rows if r[col].lower()=="human"]
    return rows

def collect(project,root):
    # Combine primary and the single full adjustment scenario with explicit labels.
    # No row-position matches or assumptions about keys; all original columns
    # (including uncertainty intervals and censoring/status) are retained.
    bases=[("primary",project)]+[(s,root/s) for s in SCENARIOS]
    for directory in (LAND,SYN,REG):
        names=set()
        for label,b in bases:
            for p in (b/directory).glob("*.csv"):
                # Draw-level samples and pointwise curves are already saved in
                # branch directories; avoid giant duplicate comparison CSVs.
                if any(k in p.name.lower() for k in ("simulation_draws","coefficient_simulation","figure3_curve","figure4_regional_curves","figure4_regional_observations")): continue
                names.add(p.name)
        for name in sorted(names):
            # Skip cross-species-only outputs and QC tables not regenerated.
            if not any((root/s/directory/name).is_file() for s in SCENARIOS): continue
            fields=["scenario"]; out=[]
            for label,b in bases:
                p=b/directory/name
                if not p.is_file(): continue
                f,r=read(p); r=human_filter(f,r)
                # Non-species-labelled products are included only if explicitly
                # human or synapse number; branch-specific diagnostics remain.
                if label=="primary" and directory==LAND and not any(k in f for k in ("species_short","species","Species","species_f","species_display")) and "human" not in name.lower():
                    continue
                for key in f:
                    if key not in fields: fields.append(key)
                out.extend({"scenario":label,**x} for x in r)
            if out: write(root/"comparison_tables"/directory.name/name,fields,out)
    align_stats(project,root)
    status=[]
    for name in SCENARIOS:
        for stage in STAGES: status.append({"scenario":name,"stage":stage,"complete":(root/name/"logs"/(stage+".complete")).is_file()})
    write(root/"stage_status.csv",list(status[0]),status)

def do_stage(project,root,b,stage,rscript):
    marker=b/"logs"/(stage+".complete"); log=b/"logs"/(stage+".log")
    if marker.is_file():
        required=[ALIGNED,ANCHOR_QC,QC] if stage=="03" else REQUIRED_TABLES[stage]
        for rel in required:
            if not (b/rel).is_file() or not (b/rel).stat().st_size:
                raise RuntimeError(f"Completed stage {stage} is missing output {b/rel}.")
        print(b.name,stage,"already complete; skipped.",flush=True); return
    if log.exists(): raise RuntimeError(f"Stage {stage} has partial/failed output: {log}. Retained; do not overwrite. Inspect the log before attempting recovery.")
    if stage!="03" and not (b/"logs/03.complete").is_file(): raise RuntimeError("Complete stage 03 first")
    if stage in ("06","07","rise") and not (b/"logs/04.complete").is_file(): raise RuntimeError("Complete stage 04 core first")
    check_original(project,root); check_branch(root,b)
    env=os.environ.copy()
    if stage!="03":
        _,a=read(b/ALIGNED); env["SHRINK_ALIGNED_ROWS"]=str(len(a))
    # Render the original alignment notebook with a separate project root.
    if stage=="03":
        code='a<-commandArgs(TRUE); setwd(a[1]); rmarkdown::render(a[2],output_dir=file.path(a[1],"reports"),knit_root_dir=a[1],envir=new.env(parent=globalenv()),quiet=FALSE)'
        cmd=[rscript,"--vanilla","-e",code,str(b),str(b/"Code"/SCRIPTS["03"])]
    else:
        cmd=[rscript,"--vanilla",str(b/"run_chunks.R"),str(b),stage]
    print(f"Running {b.name} / {stage}; live log: {log}",flush=True)
    with log.open("x") as f:
        # Stream lines to both log and console; R progress messages identify expensive chunks.
        proc=subprocess.Popen(cmd,cwd=b,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in proc.stdout:
                f.write(line); f.flush()
                if (stage!="03" and ("START " in line or "DONE  " in line or "Human maximum-rise simulation" in line)) or (stage=="03" and any(k in line for k in ("processing file:", "Output created:", "Error:", "Execution halted", "unnamed-chunk-"))):
                    print(line.rstrip(),flush=True)
            rc=proc.wait()
        except KeyboardInterrupt:
            proc.terminate(); proc.wait(); raise
    if rc!=0: raise RuntimeError(f"Failed {b.name} / {stage}. See {log}. Partial output retained.")
    required=[ALIGNED,ANCHOR_QC,QC] if stage=="03" else REQUIRED_TABLES[stage]
    for rel in required:
        if not (b/rel).is_file() or not (b/rel).stat().st_size: raise RuntimeError(f"Missing required output {b/rel}")
    if stage=="03": align_stats(project,root)
    marker.touch()
    check_original(project,root); check_branch(root,b)
    collect(project,root)
    print(f"Completed {b.name} / {stage}",flush=True)

def trajectory_comparison(project,root,rscript):
    """Compare the exact Figure 2 fitted grids; scale each to its own lower
    reference and primary peak (not the absolute/global maximum).
    """
    b=root/SCENARIOS[0]
    if not (b/"logs/04.complete").is_file():
        return
    out=root/"trajectory_comparison"
    out.mkdir(exist_ok=True)
    # Extract saved RDS objects read-only; no model refit or re-prediction.
    rcode=r'''a<-commandArgs(TRUE)
    for (i in 1:2) {
      x<-readRDS(a[i]); label<-c("primary","shrinkage_adjusted")[i]
      stopifnot(all(c("trajectories","scale_summary") %in% names(x)))
      t<-x$trajectories
      t<-t[as.character(t$species_short)=="human",,drop=FALSE]
      s<-x$scale_summary
      s<-s[as.character(s$species_short)=="human",,drop=FALSE]
      stopifnot(nrow(s)==1L,nrow(t)>0L)
      write.csv(t,file.path(a[3],paste0(label,"_trajectories.csv")),row.names=FALSE)
      write.csv(s,file.path(a[3],paste0(label,"_scale_summary.csv")),row.names=FALSE)
    }'''
    subprocess.run([rscript,"--vanilla","-e",rcode,str(project/LAND/"Figure2_plot_data.rds"),
                    str(b/LAND/"Figure2_plot_data.rds"),str(out)],check=True)
    report, points=compare_curves(out)
    write(out/"shrinkage_curve_comparison_summary.csv",list(report),[report])
    write(out/"shrinkage_curve_comparison_points.csv",list(points[0]),points)
    print("Mean absolute trajectory difference (percentage points): "+
          format(report["mean_absolute_difference_percentage_points"],".6f"),flush=True)

def compare_curves(folder):
    def load(label):
        _, rr=read(folder/(label+"_trajectories.csv"))
        _, ss=read(folder/(label+"_scale_summary.csv"))
        if len(ss)!=1: raise RuntimeError("Expected one human scale summary per trajectory.")
        low=float(ss[0]["prepeak_min_height"]); peak=float(ss[0]["primary_peak_height"])
        if not math.isfinite(low) or not math.isfinite(peak) or not peak>low:
            raise RuntimeError("Invalid primary-peak amplitude.")
        rows=sorted((float(r["x"]),100*(float(r["y_arb_mmnorm"])-low)/(peak-low)) for r in rr)
        if not rows or len({x for x,y in rows})!=len(rows) or not all(
            math.isfinite(x) and math.isfinite(y) for x,y in rows):
            raise RuntimeError("Invalid or duplicate fitted grid values.")
        return rows
    a=load("primary"); b=load("shrinkage_adjusted")
    if len(a)!=len(b) or any(not math.isclose(x,u,rel_tol=0,abs_tol=1e-10)
                             for (x,y),(u,v) in zip(a,b)):
        raise RuntimeError("Human log-age grids differ; inspect before comparing curves.")
    points=[dict(log_gestational_age=x,primary_peak_relative_percent=y,
                 adjusted_peak_relative_percent=v,absolute_difference_percentage_points=abs(y-v))
            for (x,y),(u,v) in zip(a,b)]
    ds=[r["absolute_difference_percentage_points"] for r in points]
    return dict(n_common_grid_points=len(ds),mean_absolute_difference_percentage_points=sum(ds)/len(ds),
                max_absolute_difference_percentage_points=max(ds)),points

def plot_adjustments(root):
    """Generate the exact three-factor method figure if matplotlib is installed.
    No statistical analysis depends on these optional plotting libraries.
    """
    try:
        import numpy as np
        import matplotlib as mpl
        mpl.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Optional adjustment plot skipped: install numpy and matplotlib, then resume this run.",flush=True)
        return
    g=280.; month_days=365./12.
    knots=np.array([(a-g)/month_days for a,s in ANCHORS]); empirical=np.array([s for a,s in ANCHORS])
    months=np.unique(np.concatenate([np.linspace(-6.5,7,700),knots]))
    months=months[months<=7+1e-10]
    relative=(1-np.interp(months,knots,empirical,left=ANCHORS[0][1]))/(1-MATURE)
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
        "font.size":9.2,"axes.labelsize":9.2,"xtick.labelsize":8.8,"ytick.labelsize":8.8,
        "axes.linewidth":.75,"xtick.major.width":.75,"ytick.major.width":.75,
        "xtick.major.size":3.4,"ytick.major.size":3.4,"pdf.fonttype":42,"ps.fonttype":42,
        "figure.facecolor":"white","savefig.facecolor":"white"})
    fig,ax=plt.subplots(figsize=(4.65,3.12))
    fig.subplots_adjust(left=.168,right=.972,bottom=.19,top=.94)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for exponent,label,color,ls in [(1,"Volume","#171717","-"),(2/3,"Area","#525252",(0,(4,2))),
                                     (1/3,"Length","#858585",(0,(1,1.7)))]:
        ax.plot(np.r_[months,7,12],np.r_[100*(1-relative**exponent),0,0],color=color,
                linestyle=ls,label=label,lw=1.85,solid_capstyle="butt",dash_capstyle="butt")
    for age in (0,7): ax.axvline(age,color="#A5A5A5",lw=.7,ls=(0,(1.5,2.5)),zorder=0)
    ax.set_xlim(-6.5,12); ax.set_ylim(0,25)
    ax.set_xticks([-6,-3,0,3,7,12],labels=["−6","−3","Birth","3","7","12"])
    ax.set_yticks([0,5,10,15,20,25])
    ax.set_xlabel("Months relative to birth"); ax.set_ylabel("Hypothesized density reduction (%)")
    ax.legend(frameon=False,loc="upper right",fontsize=9,handlelength=2.8,borderaxespad=.5)
    ax.text(7.3,3.7,"7-month cutoff",ha="left",va="bottom",fontsize=8.1,color="#6A6A6A")
    ax.tick_params(direction="out",pad=3)
    name=root/"shrinkage_adjustment_factors"
    fig.savefig(name.with_suffix(".pdf")); fig.savefig(name.with_suffix(".png"),dpi=600)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=Path.cwd());p.add_argument("--rscript",default="Rscript")
    p.add_argument("--prepare-only",action="store_true");p.add_argument("--resume",type=Path)
    p.add_argument("--stages",default="03,04,06,07,rise",help="Ordered comma-separated stages: 03,04,06,07,rise (all by default; rise is slow and separate).")
    args=p.parse_args(); project=args.project.expanduser().resolve()
    stages=args.stages.split(",")
    if any(s not in STAGES for s in stages) or stages!=[s for s in STAGES if s in stages]: p.error("Stages must be an ordered subset of 03,04,06,07,rise")
    root=args.resume.expanduser().resolve() if args.resume else prepare(project,args.rscript)
    if root.parent!=project or root.name!=RUN_DIRECTORY: raise RuntimeError("Not the intended isolated run folder")
    check_original(project,root)
    manifest=json.loads((root/"manifest.json").read_text())
    if manifest.get("runner_version")!=RUNNER_VERSION or manifest.get("runner_sha256")!=sha(Path(__file__)):
        raise RuntimeError("This is not a run prepared by this public-release script/version.")
    if not (root/"preflight.complete").exists(): raise RuntimeError("Preflight did not finish")
    for name in SCENARIOS: check_branch(root,root/name)
    print("Run folder:",root,flush=True)
    if not args.prepare_only:
        for stage in stages:
            for name in SCENARIOS: do_stage(project,root,root/name,stage,args.rscript)
    collect(project,root)
    if not args.prepare_only:
        trajectory_comparison(project,root,args.rscript)
    plot_adjustments(root)
    check_original(project,root)
    for name in SCENARIOS: check_branch(root,root/name)
    print("Comparison tables:",root/"comparison_tables",flush=True)
    print("Review alignment QC, model convergence, landmark localization and simulation diagnostics before interpreting results.",flush=True)
if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Stopped by user. Partial outputs retained in the isolated run folder.")
    except (RuntimeError, FileNotFoundError, subprocess.CalledProcessError) as e:
        sys.exit("Sensitivity run stopped: "+str(e))
