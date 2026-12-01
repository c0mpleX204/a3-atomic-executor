# A3 agentic packing harness

This harness runs the A3 cookie-packing scenarios in MuJoCo. It gives the visual Planner each destination column's feasible batch size before requesting the next move. When the source and destination each have one candidate, grounding stays local. The motion solver checks reachability, contact, slip, and release. A local Evaluator checks the target boxes after release.

Use Python 3.12, the dependencies in [requirements.txt](../requirements.txt), and an A3 simulator checkout at revision `a61b13fe7253a262781b42253a0d382bf67a98e1`. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python vla_platform/scripts/run_vulcan_constraints.py --scenario two-boxes --seed 13001 --geometry rgbd --sim-root ../a3_dual_arm_sim --preflight
```

Preflight initializes the scene and the RGB-D geometry without sending model requests. Remove `--preflight` to run an episode, and use a fresh output directory for each run.

In PowerShell on Windows, enter a personal API key with the hidden input prompt.

```powershell
pwsh -NoProfile -File vla_platform/scripts/set_vulcan_bailian_key.ps1 -Provider SiliconFlow
```

The script stores the key in a user-encrypted local file. Select `--provider siliconflow` to use `Qwen/Qwen3.8-27B`. The default provider is Bailian. With `-Provider Bailian`, the same script configures a separate local key for that provider.

```sh
python vla_platform/scripts/run_vulcan_constraints.py --scenario two-boxes --seed 13001 --geometry rgbd --provider siliconflow --sim-root ../a3_dual_arm_sim --output artifacts/harness-two-boxes-13001
```

The local Evaluator is the default for `--geometry rgbd`. Select `--placement-verification api` to run the previous API-based path. In the two-box 5+5 task, the local Evaluator checks each active box during packing and both boxes before completion. Scenarios with slot constraints also check slot occupancy.

`report.json` contains the episode outcome, independent simulator score, timing, and API use. `events.json` records planning, candidate selection, and verification. A rollout that stops with `placement_unverified` also saves the state after release for inspection.
