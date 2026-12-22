#!/usr/bin/env python3
"""Write the inputs of the MF6 autotests of phases 9-11 and run mf6 on them (T9.0).

    REFERENCE_DIR=/path/to/reference python3 -I validation/make_autotests.py [names...]

Sets up a throwaway `uv` environment (pinned and hashed in
autotest_requirements.txt) with FloPy under $REFERENCE_DIR/autotests/venv, and the
three executables some tests need to build their grids or their comparison model
(triangle, gridgen, mp7, from a pinned MODFLOW-ORG/executables release). It copies
$REFERENCE_DIR/modflow6/autotest into $REFERENCE_DIR/autotests/harness and runs each
test module there with pytest, so the models are built by the autotests themselves.
Results:

    $REFERENCE_DIR/autotests/<name>/<case>/    workspace of one test instance
    $REFERENCE_DIR/autotests/<name>/manifest.json
    validation/autotests.toml                  cases and simulation folders (committed)

`<name>` is the test module without `test_` and, for GWT, without `gwt_`: `adv01`
is test_gwt_adv01.py, `gwe_ssm02` test_gwe_ssm02.py, `prt_fmi` test_prt_fmi.py. A
name whose directory already has a manifest.json is skipped unless --force.
Options: --force, --jobs N (parallel pytest processes, default 8), --toml-only
(only rewrite validation/autotests.toml from the manifests).

Python standard library only.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REFERENCE = Path(os.environ.get("REFERENCE_DIR", REPO / "reference")).resolve()
ROOT = REFERENCE / "autotests"
VENV = ROOT / "venv"
EXES = ROOT / "exes"
HARNESS = ROOT / "harness"
MF6DIR = REFERENCE / "mf6.8.2_linux" / "bin"
REQUIREMENTS = REPO / "validation" / "autotest_requirements.txt"
TOML = REPO / "validation" / "autotests.toml"

EXES_URL = "https://github.com/MODFLOW-ORG/executables/releases/download/30.0/linux.zip"
EXES_SHA256 = "28212cd1800ccf7667effab15eea901732ab90a595188c28a03b501857c23df0"
EXES_NAMES = ("triangle", "gridgen", "mp7")

# autotest name -> (test module, tier of PLAN.md section 4.3, task card that uses it).
# Tier "" : named by a card but not in a tier row of section 4.3.
TESTS = {}


def _add(card, tier, prefix, *names):
    for n in names:
        # GWT names are short; GWE and PRT keep their prefix (gwe_ssm02 != ssm02)
        key = n if prefix in ("", "gwt_") else prefix + n
        TESTS[key] = (f"test_{prefix}{n}.py", tier, card)


# phase 9 (GWT)
_add("T9.2", "GT1", "gwt_", "fmi01", "fmi02", "fmi03", "fmi04")
_add("T9.3", "GT1", "gwt_", "adv01", "adv02", "adv03", "adv04", "disu01")
_add("T9.3", "GT1", "", "tsp_adv_ats", "tsp_adv_ats_dtadj")
_add("T9.4", "", "gwt_", "src01", "src02_ha", "ssm01fmi", "ssm02", "ssm03", "ssm04", "ssm05",
     "spc_ts", "obs01", "obs02", "dvscale")
_add("T9.5", "GT1", "gwt_", "dsp01")
_add("T9.5", "", "gwt_", "dsp02", "dsp03", "dsp04", "dsp05_noadv", "dsp06")
_add("T9.7", "", "gwt_", "adv05")
_add("T9.8", "GT1", "gwt_", "mst01", "mst02", "mst03", "mst04_noadv", "mst05", "mst06_noadv",
     "mst07_1storder", "mst08")
_add("T9.8", "", "gwt_", "moc3d01_zod")
_add("T9.9", "GT4", "gwt_", "ist01", "ist02", "ist03")
_add("T9.10", "GT6", "gwt_", "adv01_gwtgwt", "adv02_gwtgwt", "adv03_gwtgwt", "dsp01_gwtgwt",
     "ats_gwtgwt")
_add("T9.10", "GT6", "", "gwtgwt_oldexg")
_add("T9.14", "GT7", "gwt_", "henry", "henry_nr", "henry_gwtgwt")
# phase 10 (GWE)
_add("T10.1", "GE1", "gwe_", "decay01", "decay02", "ssm01", "ssm02", "ssm03", "fmi01", "obs",
     "bad_input")
_add("T10.2", "GE1", "gwe_", "vs_gwt", "cnd", "stallman")
_add("T10.2", "GE4", "gwe_", "drycell_cnd0", "drycell_cnd1", "drycell_cnd2")
_add("T10.3", "GE2", "gwe_", "esl01", "esl02", "esl_analyt_sln")
_add("T10.4", "GE4", "", "gwegwe_exchng_with_comp2gwt")
_add("T10.4", "GE4", "gwe_", "split_analyt")
_add("T10.6", "GE5", "gwt_", "buy_solute_heat")
# phase 11 (PRT)
_add("T11.1", "PT1", "prt_", "fmi")
_add("T11.1", "", "prt_", "iflowface", "faceflows")
_add("T11.2", "", "prt_", "rotated_rect", "release_point_edge", "clamp")
_add("T11.3", "PT1", "prt_", "release_timing", "stop_zones", "weak_sinks")
_add("T11.3", "", "prt_", "release_coord_check", "stoptime_before_release", "iflowface_stopzone")
_add("T11.4", "PT1", "prt_", "budget", "track_events")
_add("T11.4", "", "prt_", "libmf6_budget")
_add("T11.5", "PT3", "prt_", "disv_vert", "quad_refinement", "vertex_order")
_add("T11.6", "PT4", "prt_", "triangle", "voronoi1", "voronoi2", "ternary_methods")
_add("T11.6", "", "prt_", "exit_solve_tolerance")
_add("T11.7", "PT5", "prt_", "dry", "watertable", "drape", "newton_disv1")
_add("T11.7", "", "prt_", "localz_celltype")
_add("T11.8", "", "prt_", "exg", "ats")
_add("T11.9", "", "prt_", "voronoi_perf")

# output files above this size are deleted to save disk (mainly the track files of
# prt_voronoi_perf, a benchmark with 10000 particles, about 1 GB each); the inputs stay,
# and run_reference.jl writes the outputs of its runs again
MAX_OUTPUT_BYTES = 50_000_000
OUTPUT_SUFFIXES = {".bud", ".cbb", ".cbc", ".csv", ".hds", ".lst", ".trk", ".ucn"}

UNSKIP = ("test_prt_voronoi_perf.py", "test_prt_libmf6_budget.py")

# appended to the harness copy of framework.py: record the workspaces of the primary
# runs (not the comparison runs) in mfgpu_runs.json, in run order.
HOOK = r'''

# added by validation/make_autotests.py
def _mfgpu_strip(workspace):
    """Remove DEV_ options (only a develop build of mf6 reads them); return them."""
    import re

    found = set()
    for path in Path(workspace).rglob("*"):
        if not path.is_file() or path.stat().st_size > 20_000_000:
            continue
        data = path.read_bytes()
        if b"\0" in data[:4096] or b"dev_" not in data.lower():
            continue
        pattern = rb"(?im)^[ \t]*(dev_\w+)[^\n]*\n"
        names = re.findall(pattern, data)
        if names:
            found.update(n.decode().upper() for n in names)
            path.write_bytes(re.sub(pattern, b"", data))
    return sorted(found)


def _mfgpu_wrap(run):
    import json

    def wrapped(self, workspace, target, *args, **kwargs):
        stripped = []
        if "mf6" in Path(target).name:
            stripped = _mfgpu_strip(workspace)
        result = run(self, workspace, target, *args, **kwargs)
        sims = getattr(self, "sims", [])
        n = getattr(self, "_mfgpu_calls", 0)
        self._mfgpu_calls = n + 1
        if n < max(1, len(sims)):
            path = self.workspace / "mfgpu_runs.json"
            log = json.loads(path.read_text()) if path.is_file() else []
            log.append({
                "case": self.name,
                "dir": os.path.relpath(workspace, self.workspace),
                "target": Path(target).name,
                "xfail": bool(args[0]) if args else False,
                "success": bool(result[0]),
                "stripped": stripped,
                "workspace": str(self.workspace),
            })
            path.write_text(json.dumps(log))
        return result

    return wrapped


TestFramework._run = _mfgpu_wrap(TestFramework._run)
'''

COMPARISON_DIRS = {"mf6", "mf6_regression", "libmf6", "mf2005", "mfnwt", "mfusg", "mflgr",
                   "mf2005s", "mt3dms", "mp7", "mp6"}


def run(cmd, **kwargs):
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def setup_venv():
    stamp = VENV / "requirements.sha256"
    digest = hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest()
    if stamp.is_file() and stamp.read_text() == digest:
        return
    if shutil.which("uv") is None:
        sys.exit("uv not found (https://docs.astral.sh/uv/)")
    if not (VENV / "bin" / "python").exists():
        run(["uv", "venv", "--quiet", "--python", "3.13", VENV])
    run(["uv", "pip", "sync", "--quiet", "--require-hashes", "--python",
         VENV / "bin" / "python", REQUIREMENTS])
    stamp.write_text(digest)


def setup_exes():
    if all((EXES / n).is_file() for n in EXES_NAMES):
        return
    tmp = ROOT / "exes.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        archive = tmp / "linux.zip"
        request = urllib.request.Request(EXES_URL, headers={"User-Agent": "reference-fetch"})
        with urllib.request.urlopen(request, timeout=600) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != EXES_SHA256:
            sys.exit(f"sha256 mismatch for {EXES_URL}")
        out = tmp / "bin"
        out.mkdir()
        with zipfile.ZipFile(archive) as z:
            for name in EXES_NAMES:
                # only these three members, written under their own fixed names
                (out / name).write_bytes(z.read(name))
                (out / name).chmod(0o755)
        if EXES.exists():
            shutil.rmtree(EXES)
        out.rename(EXES)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def setup_harness():
    source = REFERENCE / "modflow6" / "autotest"
    if not source.is_dir():
        sys.exit(f"no autotests at {source}; run validation/fetch_reference.sh")
    shutil.rmtree(HARNESS, ignore_errors=True)  # our own copy
    shutil.copytree(source, HARNESS / "autotest",
                    ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    with open(HARNESS / "autotest" / "framework.py", "a") as f:
        f.write(HOOK)
    # two tests are skipped upstream ("run manually", "storage term disagreement");
    # their inputs are wanted all the same
    for name in UNSKIP:
        path = HARNESS / "autotest" / name
        path.write_text(re.sub(r"(?m)^@pytest\.mark\.skip\(.*\n", "", path.read_text()))
    downloaded = HARNESS / "bin" / "downloaded"
    downloaded.mkdir(parents=True)
    for name in ("mf6", "libmf6.so", "mf5to6", "zbud6"):
        (HARNESS / "bin" / name).symlink_to(MF6DIR / name)
    for name in EXES_NAMES:
        (downloaded / name).symlink_to(EXES / name)


def normal_termination(folder):
    listing = folder / "mfsim.lst"
    return listing.is_file() and "Normal termination of simulation" in listing.read_text(errors="replace")


def pytest_results(xml):
    """pytest outcomes: {test id: (outcome, message)}."""
    out = {}
    if not xml.is_file():
        return out
    for case in ET.parse(xml).getroot().iter("testcase"):
        outcome, message = "passed", ""
        for child in case:
            if child.tag in ("failure", "error", "skipped"):
                outcome = child.tag
                message = (child.get("message") or "").splitlines()[0][:300] if child.get("message") else ""
        out[case.get("name")] = (outcome, message)
    return out


def case_folders(workspace):
    """Simulation folders of a kept workspace, in run order."""
    log = workspace / "mfgpu_runs.json"
    runs = json.loads(log.read_text()) if log.is_file() else []
    folders, case, xfail, stripped = [], None, [], set()
    for r in runs:
        stripped.update(r.get("stripped", []))
        case = r["case"]
        d = r["dir"]
        if r["target"] not in ("mf6", "libmf6.so") or d.startswith("..") or d in folders:
            continue
        if d != "." and d.split("/")[0] in COMPARISON_DIRS:
            continue
        folders.append(d)
        if r["xfail"]:
            xfail.append(d)
    # simulations run outside the framework (e.g. from a check function)
    for nam in sorted(workspace.rglob("mfsim.nam")):
        d = str(nam.parent.relative_to(workspace))
        if d in folders or (d != "." and d.split("/")[0] in COMPARISON_DIRS):
            continue
        folders.append(d)
    return case, folders, xfail, sorted(stripped)


def make_paths_relative(workspace, original):
    """Some autotests write absolute paths of their temporary workspace into the inputs
    (FMI6 files); make them relative to the simulation folder, mf6's working directory."""
    prefix = original.encode() + b"/"
    for path in workspace.rglob("*"):
        if (not path.is_file() or path.is_symlink() or path.suffix in OUTPUT_SUFFIXES
                or path.name == "mfgpu_runs.json" or path.stat().st_size > 20_000_000):
            continue
        data = path.read_bytes()
        if prefix not in data:
            continue
        folder = path.parent
        while folder != workspace and not (folder / "mfsim.nam").is_file():
            folder = folder.parent
        relative = os.path.relpath(workspace, folder)
        path.write_bytes(data.replace(prefix, b"" if relative == "." else relative.encode() + b"/"))


def run_test(name):
    module, tier, card = TESTS[name]
    final = ROOT / name
    tmp = ROOT / f"{name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    keep = tmp / "keep"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(
        PATH=os.pathsep.join([str(HARNESS / "bin"), str(EXES), str(VENV / "bin"), env.get("PATH", "")]),
        PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", OMP_NUM_THREADS="1",
    )
    cmd = [str(VENV / "bin" / "python"), "-m", "pytest", "-q", "-p", "no:cacheprovider", module,
           "--keep", str(keep), "--basetemp", str(tmp / "base"), "--junitxml", str(tmp / "junit.xml")]
    with open(tmp / "pytest.log", "w") as log:
        try:
            code = subprocess.run(cmd, cwd=HARNESS / "autotest", env=env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=3600).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    results = pytest_results(tmp / "junit.xml")
    out = tmp / "out"
    out.mkdir()
    cases = []
    used = set()
    kept = sorted(keep.iterdir()) if keep.is_dir() else []
    for workspace in kept:
        case, folders, xfail, stripped = case_folders(workspace)
        if not folders:
            continue
        stem = re.sub(r"\d+$", "", workspace.name).rstrip("_")
        label = re.sub(r"[^A-Za-z0-9_.-]+", "-", case or stem).strip("-.") or "case"
        k, unique = 1, label
        while unique in used:
            k += 1
            unique = f"{label}-{k}"
        used.add(unique)
        log = workspace / "mfgpu_runs.json"
        if log.is_file():
            make_paths_relative(workspace, json.loads(log.read_text())[0]["workspace"])
        workspace.rename(out / unique)
        for d in (out / unique).iterdir():  # outputs of the comparison runs
            if d.is_dir() and d.name in COMPARISON_DIRS and d.name not in folders:
                shutil.rmtree(d)
        pruned = []
        for path in sorted((out / unique).rglob("*")):
            if (path.is_file() and not path.is_symlink() and path.suffix in OUTPUT_SUFFIXES
                    and path.stat().st_size > MAX_OUTPUT_BYTES):
                pruned.append(str(path.relative_to(out / unique)))
                path.unlink()
        cases.append({
            "case": unique,
            "folders": folders,
            "xfail": xfail,
            "stripped": stripped,
            "pruned": pruned,
            "terminated": [normal_termination(out / unique / d) for d in folders],
        })
    manifest = {
        "name": name, "module": module, "tier": tier, "card": card, "pytest_exit": code,
        "tests": {k: {"outcome": v[0], "message": v[1]} for k, v in results.items()},
        "cases": sorted(cases, key=lambda c: c["case"]),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    shutil.copy(tmp / "pytest.log", out / "pytest.log")
    if final.exists():
        shutil.rmtree(final)  # our own output, replaced on --force or an incomplete run
    out.rename(final)
    shutil.rmtree(tmp, ignore_errors=True)
    outcomes = [v[0] for v in results.values()]
    print(f"{name:32s} exit={code} cases={len(cases)} "
          + " ".join(f"{o}={outcomes.count(o)}" for o in sorted(set(outcomes))), flush=True)


def toml_str(s):
    return json.dumps(s)


def toml_list(xs):
    return "[" + ", ".join(toml_str(x) for x in xs) + "]"


def reason_without_cases(manifest):
    messages = [t["message"] for t in manifest["tests"].values() if t["outcome"] != "passed"]
    if messages:
        return f"no simulation written; pytest: {messages[0]}"
    return f"no simulation written (pytest exit {manifest['pytest_exit']})"


def write_toml():
    lines = [
        "# MF6 autotest inputs of phases 9-11. GENERATED by validation/make_autotests.py;",
        "# do not edit by hand. Workspaces are in $REFERENCE_DIR/autotests/<name>/<case>/;",
        "# `folders` are the simulation folders in a workspace, in run order. `failed` lists",
        "# the folders in which mf6 did not terminate normally (expected ones also in `xfail`).",
        "# `stripped` lists DEV_ options removed from the input: release mf6 6.8.2 rejects",
        "# them, so the case runs without the development behaviour the test selects.",
        "",
    ]
    missing = []
    for name in sorted(TESTS):
        module, tier, card = TESTS[name]
        path = ROOT / name / "manifest.json"
        if not path.is_file():
            missing.append(name)
            continue
        m = json.loads(path.read_text())
        outcomes = [t["outcome"] for t in m["tests"].values()]
        lines += [f"[autotests.{name}]", f"module = {toml_str(module)}", f"tier = {toml_str(tier)}",
                  f"card = {toml_str(card)}",
                  "pytest = { " + ", ".join(f"{o} = {outcomes.count(o)}" for o in sorted(set(outcomes))) + " }"]
        if not m["cases"]:
            lines.append(f"reason = {toml_str(reason_without_cases(m))}")
        lines.append("")
        for c in m["cases"]:
            lines.append(f"[autotests.{name}.cases.{toml_str(c['case'])}]")
            lines.append(f"folders = {toml_list(c['folders'])}")
            if c["xfail"]:
                lines.append(f"xfail = {toml_list(c['xfail'])}")
            if c.get("stripped"):
                lines.append(f"stripped = {toml_list(c['stripped'])}")
            if c.get("pruned"):
                lines.append(f"pruned = {toml_list(c['pruned'])}")
            failed = [d for d, ok in zip(c["folders"], c["terminated"]) if not ok]
            if failed:
                lines.append(f"failed = {toml_list(failed)}")
            lines.append("")
    TOML.write_text("\n".join(lines))
    if missing:
        print("not generated yet:", " ".join(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--toml-only", action="store_true")
    args = parser.parse_args()
    unknown = [n for n in args.names if n not in TESTS]
    if unknown:
        sys.exit(f"unknown autotest name(s): {' '.join(unknown)}")
    if not args.toml_only:
        names = args.names or sorted(TESTS)
        absent = [n for n in names if not (REFERENCE / "modflow6" / "autotest" / TESTS[n][0]).is_file()]
        if absent:
            sys.exit(f"no test module for: {' '.join(absent)}")
        todo = [n for n in names if args.force or not (ROOT / n / "manifest.json").is_file()]
        if todo:
            ROOT.mkdir(parents=True, exist_ok=True)
            setup_venv()
            setup_exes()
            setup_harness()
            with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
                list(pool.map(run_test, todo))
    write_toml()


if __name__ == "__main__":
    main()
