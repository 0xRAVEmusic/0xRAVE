"""
0xRAVE Parallel Blind Critic Jury Workflow (executed via Antigravity `run_workflow`).

Args expected:
  - render_dir (str): Path to the rendered track directory (e.g. renders/0x001_neon_protocol_final)
  - revision_round (int, optional): 1..3 (default: 1)
  - project_root (str, optional): Defaults to repository root
"""
import json
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(args.get("project_root", str(Path.cwd())))
RENDER_DIR = Path(args["render_dir"])
REVISION_ROUND = int(args.get("revision_round", 1))
PYTHON_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
CLI_SCRIPT = PROJECT_ROOT / "0xrave.py"

phase("1. Prepare Blind Evidence Packet")
prep_cmd = [
    str(PYTHON_EXE),
    str(CLI_SCRIPT),
    "jury-prep",
    str(RENDER_DIR),
    "--round",
    str(REVISION_ROUND),
]
prep_res = subprocess.run(prep_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
if prep_res.returncode != 0:
    raise RuntimeError(f"jury-prep failed:\n{prep_res.stderr}\n{prep_res.stdout}")
log(f"Blind evidence packet ready for {RENDER_DIR.name} (round {REVISION_ROUND})")

prompts_file = RENDER_DIR / "jury_packet" / "critic_prompts.json"
bundle = json.loads(prompts_file.read_text(encoding="utf-8"))
critic_jobs = bundle["critics"]
critic_schema = bundle["schema"]

phase("2. Parallel Blind 5-Critic Evaluation (model=inherit)")
log(f"Launching {len(critic_jobs)} independent blind critics in parallel (type=research, model=inherit)...")
reviews = await parallel(
    critic_jobs,
    lambda job: agent(
        job["prompt"],
        schema=critic_schema,
        role=job["role"],
        type_name="research",
        model="inherit",
    ),
)

raw_reviews_path = RENDER_DIR / "jury_packet" / f"raw_reviews_r{REVISION_ROUND}.json"
raw_reviews_path.write_text(json.dumps(reviews, indent=2, ensure_ascii=False), encoding="utf-8")

phase("3. Double-Gate Verdict & Catalog Recording")
rec_cmd = [
    str(PYTHON_EXE),
    str(CLI_SCRIPT),
    "jury-record",
    str(RENDER_DIR),
    str(raw_reviews_path),
    "--round",
    str(REVISION_ROUND),
]
rec_res = subprocess.run(rec_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
log(rec_res.stdout.strip())
if rec_res.stderr.strip():
    log(rec_res.stderr.strip())

report_path = RENDER_DIR / "critic_report.json"
report = json.loads(report_path.read_text(encoding="utf-8"))
log(f"FINAL VERDICT: {report['verdict']} | Weighted Score: {report['weighted_score']}/10 | Reason: {report['reason']}")
print(json.dumps({
    "verdict": report["verdict"],
    "weighted_score": report["weighted_score"],
    "scores": report["scores"],
    "floor_breaches": report["floor_breaches"],
    "veto_triggered": report["veto_triggered"],
    "reason": report["reason"],
    "fix_tickets": report["fix_tickets"],
    "report_path": str(report_path),
}, indent=2, ensure_ascii=False))
