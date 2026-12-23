#!/usr/bin/env python3
"""
Drive MemoryAgent over SWE-bench instances — the B2 memory-management arms.

A trimmed copy of mini-swe-agent's own swebench runner that REUSES its helpers
(environment setup, dataset loading, preds writing, slicing) and only swaps the
agent class for scripts/memory_agent.py:MemoryAgent, threading the memory policy
through. Output layout is identical to the stock runner (preds.json +
<iid>/<iid>.traj.json) so the Apptainer scorer and analyze_eval.py work
unchanged; MemoryAgent additionally drops <iid>/memory_trace.json.

Usage (same knobs as serve_and_run, plus the memory ones):
  python scripts/run_memory_swebench.py \
    -m hosted_vllm/Qwen/Qwen3.6-35B-A3B -c swebench.yaml -c configs/api_override_inline_X.yaml \
    --subset verified --split test --slice 0:5 --workers 4 --environment-class singularity \
    --memory-policy summarize --context-cap 32000 --summarize-at 28000 \
    -o runs/mem_a2_summarize
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

from datasets import load_dataset

from minisweagent.config import get_config_from_spec
from minisweagent.models import get_model
from minisweagent.run.benchmarks.swebench import (
    DATASET_MAPPING,
    filter_instances,
    get_sb_environment,
    update_preds_file,
    remove_from_preds_file,
)
from minisweagent.utils.serialize import recursive_merge

sys.path.insert(0, str(Path(__file__).resolve().parent))
from testbed_env import activate_testbed, check_flags, isolate, probe  # noqa: E402
from memory_agent import (ANY_TOOL_RULE, MemoryAgent, build_system_addendum, patch_instance_template_v21,  # noqa: E402
                          patch_tool_rule)

# Counterfactual replay (docs/preregistration_flaws.md): REPLAY_MANIFEST is a JSON file
# {"src_run": "runs/<A1 run>", "entries": {instance_id: {"step": k, "rule": r, "flaw": f}}}.
# RULES=manifest gives each instance its entry's rule; RULES= (empty) is the no-rule control.
REPLAY = json.loads(Path(os.environ["REPLAY_MANIFEST"]).read_text()) if os.environ.get("REPLAY_MANIFEST") else None
# TESTBED_ENV=1: run agent commands in the task's testbed conda env (scripts/testbed_env.py).
FIX_ENV = os.environ.get("TESTBED_ENV") == "1"
# NO_INTERNET=1: no network inside the task container. KEEP_TMP=1: one /tmp per task (scripts/testbed_env.py).
NO_INTERNET = os.environ.get("NO_INTERNET") == "1"
KEEP_TMP = os.environ.get("KEEP_TMP") == "1"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("run_memory")


def local_sif_env(config: dict, instance: dict):
    """mini-swe-agent's get_sb_environment always builds from
    "docker://" + image, so every instance re-fetches the Docker Hub manifest —
    which Hub counts as a pull even when the layers are cached locally. At
    9 jobs x 99 instances that is ~891 manifest GETs against a ~200/6h limit, and
    it wiped out two full runs with TOOMANYREQUESTS. If a prebuilt .sif exists
    (see scripts/prefetch_agent_images.py) point singularity at the local file so
    the run never contacts Docker Hub at all."""
    sif_dir = os.environ.get("SWEBENCH_SIF_DIR")
    if sif_dir and config.get("environment", {}).get("environment_class") in ("singularity", "contree"):
        from minisweagent.run.benchmarks.swebench import get_swebench_docker_image_name
        from minisweagent.environments import get_environment
        img = get_swebench_docker_image_name(instance)
        sif = Path(sif_dir) / (img.split("/")[-1].replace(":", "_") + ".sif")
        if sif.exists() and sif.stat().st_size > 0:
            env_config = {**config.get("environment", {})}
            env_config["image"] = str(sif)
            return get_environment(env_config)
        log.warning(f"no local sif for {instance['instance_id']} ({sif}); falling back to docker://")
    return get_sb_environment(config, instance)


def process_instance(instance: dict, output_dir: Path, config: dict, mem_cfg: dict) -> str:
    iid = instance["instance_id"]
    inst_dir = output_dir / iid
    inst_dir.mkdir(parents=True, exist_ok=True)
    remove_from_preds_file(output_dir / "preds.json", iid)
    (inst_dir / f"{iid}.traj.json").unlink(missing_ok=True)

    model = get_model(config=config.get("model", {}))
    task = instance["problem_statement"]
    agent = None
    exit_status = result = None
    extra_info = {}
    tmp_dir = None
    try:
        env = local_sif_env(config, instance)
        if FIX_ENV:
            activate_testbed(env)
        # canary: which Python does the agent's shell run? Always recorded; fatal only with the fix on.
        env_probe = probe(env)
        (inst_dir / "env_probe.json").write_text(json.dumps(env_probe, indent=1))
        if FIX_ENV and not env_probe["ok"]:
            raise RuntimeError(f"env canary failed: agent shell runs {env_probe.get('prefix')!r}, utc {env_probe.get('utc')!r} ({env_probe})")
        cfg = dict(mem_cfg)
        if REPLAY:
            e = REPLAY["entries"][iid]
            cfg["replay"] = {"raw": str(Path(REPLAY["src_run"]) / iid / "raw_messages.json"), "step": e["step"]}
            if cfg.get("rules") == "manifest":
                cfg["rules"] = e["rule"]
        if cfg.get("rules") == "manifest":
            cfg["rules"] = ""
        if NO_INTERNET or KEEP_TMP:   # last, so nothing above needs the network
            tmp_dir = tempfile.mkdtemp(prefix="swe_agent_tmp_") if KEEP_TMP else None
            env_probe["isolation"] = isolate(env, NO_INTERNET, tmp_dir)   # raises if it does not hold
            (inst_dir / "env_probe.json").write_text(json.dumps(env_probe, indent=1))
        agent = MemoryAgent(model, env, **cfg, **config.get("agent", {}))
        info = agent.run(task)
        exit_status, result = info.get("exit_status"), info.get("submission")
    except Exception as e:  # noqa: BLE001
        log.error(f"[{iid}] {type(e).__name__}: {e}")
        exit_status, result = type(e).__name__, ""
        extra_info = {"traceback": traceback.format_exc(), "exception_str": str(e)}
    finally:
        if agent is not None:
            agent.save(
                inst_dir / f"{iid}.traj.json",
                {"info": {"exit_status": exit_status, "submission": result, **extra_info}, "instance_id": iid},
            )
        update_preds_file(output_dir / "preds.json", iid, model.config.model_name, result or "")
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    log.info(f"[{iid}] done: {exit_status}")
    return iid


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", default="verified")
    ap.add_argument("--split", default="test")
    ap.add_argument("--slice", dest="slice_spec", default="")
    ap.add_argument("--filter", dest="filter_spec", default="")
    ap.add_argument("--instance-ids", default="", help="comma list; overrides slice/filter")
    ap.add_argument("--instance-ids-file", default="", help="path to a file of instance ids "
                    "(comma- and/or newline-separated); overrides slice/filter. Use this instead "
                    "of --instance-ids for large sets: sbatch --export is itself comma-separated, "
                    "so a comma-list passed through it gets truncated to the first id.")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("-w", "--workers", type=int, default=1)
    ap.add_argument("-m", "--model", default=None)
    ap.add_argument("-c", "--config", action="append", default=[])
    ap.add_argument("--environment-class", default="singularity")
    # memory knobs
    ap.add_argument("--memory-policy", choices=["none", "summarize", "acm", "acm_nudge", "mask"], default="none")
    ap.add_argument("--harness", choices=["v1", "v2", "v2.1"], default=os.environ.get("HARNESS", "v1"),
                    help="v1 = all runs before Nov 18 2026; v2 = ACM-faithful (docs/acm_vs_ours.md)")
    ap.add_argument("--marker-all-arms", action="store_true",
                    default=os.environ.get("MARKER_ALL_ARMS", "0") == "1",
                    help="v2: show A1/A2 the [CURRENT CONTEXT TOKEN] marker too, as ACM's ReAct gets it")
    ap.add_argument("--context-cap", type=int, default=32000)
    ap.add_argument("--summarize-at", type=int, default=28000)
    ap.add_argument("--keep-last-k", type=int, default=6)
    ap.add_argument("--mask-window", type=int, default=int(os.environ.get("MASK_WINDOW", 10)),
                    help="mask policy: tool observations kept verbatim (The Complexity Trap)")
    ap.add_argument("--redo-existing", action="store_true")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    ds_path = DATASET_MAPPING.get(args.subset, args.subset)
    log.info(f"Loading {ds_path} [{args.split}]")
    instances = list(load_dataset(ds_path, split=args.split))
    id_text = args.instance_ids
    if args.instance_ids_file:
        id_text = (id_text + "," + Path(args.instance_ids_file).read_text()) if id_text \
            else Path(args.instance_ids_file).read_text()
    if REPLAY and not id_text.strip():
        id_text = ",".join(REPLAY["entries"])
    if id_text.strip():
        want = {s.strip() for s in id_text.replace("\n", ",").split(",") if s.strip()}
        instances = [i for i in instances if i["instance_id"] in want]
        log.info(f"instance-id filter: {len(want)} requested, {len(instances)} matched in dataset")
    else:
        instances = filter_instances(instances, filter_spec=args.filter_spec, slice_spec=args.slice_spec)
    if REPLAY:  # a replay runs exactly the manifest's instances (an INSTANCE_FILE can only narrow it)
        instances = [i for i in instances if i["instance_id"] in REPLAY["entries"]]
        log.info(f"replay: {len(instances)} instances from {os.environ['REPLAY_MANIFEST']}")

    if not args.redo_existing and (out / "preds.json").exists():
        done = set(json.loads((out / "preds.json").read_text()).keys())
        instances = [i for i in instances if i["instance_id"] not in done]
        log.info(f"Skipping {len(done)} already-done instances")

    # build config
    configs = [get_config_from_spec(spec) for spec in args.config]
    configs.append({"model": {"model_name": args.model} if args.model else {}})
    config = recursive_merge(*configs) if configs else {}
    config.setdefault("agent", {})
    if args.environment_class:
        config.setdefault("environment", {})["environment_class"] = args.environment_class
    check_flags(bool(REPLAY), FIX_ENV)
    if args.memory_policy == "acm_nudge" and args.harness not in ("v2", "v2.1"):
        ap.error("acm_nudge is a v2 policy; in v1, 'acm' already nudges")
    # v1: ACM addendum on A3 only. v2: context-window line on every arm, plus
    # ACM's memory header and strategy on A3 (build_system_addendum).
    config["agent"]["system_template"] = (config["agent"].get("system_template", "")
                                          + build_system_addendum(args.memory_policy, args.harness,
                                                                  args.context_cap))
    if args.harness == "v2.1":
        # submit_patch replaces swebench.yaml's three-step patch.txt submission
        config["agent"]["instance_template"] = patch_instance_template_v21(
            config["agent"].get("instance_template", ""))
    if ANY_TOOL_RULE:
        config["agent"]["instance_template"], config["model"]["format_error_template"] = patch_tool_rule(
            config["agent"].get("instance_template", ""), config["model"].get("format_error_template", ""))

    mem_cfg = {
        "memory_policy": args.memory_policy,
        "context_cap": args.context_cap,
        "summarize_at": args.summarize_at,
        "keep_last_k": args.keep_last_k,
        "harness": args.harness,
        "marker_all_arms": args.marker_all_arms,
        "mask_window": args.mask_window,
        "rules": os.environ.get("RULES", ""),
    }
    log.info(f"Running {len(instances)} instances | policy={args.memory_policy} harness={args.harness} "
             f"cap={args.context_cap} summarize_at={args.summarize_at} "
             f"marker_all_arms={args.marker_all_arms} workers={args.workers}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_instance, inst, out, config, mem_cfg): inst["instance_id"] for inst in instances}
        for f in concurrent.futures.as_completed(futs):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                log.error(f"[{futs[f]}] uncaught: {e}")

    log.info(f"Done. preds -> {out}/preds.json")


if __name__ == "__main__":
    main()
