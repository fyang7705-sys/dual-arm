#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/src:$ROOT/third_party:$ROOT/third_party/XPolicyLab:${PYTHONPATH:-}"
cd "$ROOT"
exec python3 - "$@" <<'PY'
import os
import sys
from pathlib import Path

from starter.cli import arguments
from starter.launch import simulator_command

_, config = arguments("simulator", ["online", *sys.argv[1:]])
if config.get("env_launch", "docker") != "native":
    from starter.sim_launch import main

    main()
    raise SystemExit(0)

config["sim_python"] = config.get("sim_python") or sys.executable
command, environment, dojo = simulator_command(config)

# Prefer the cuRobo version shipped with this RoboDojo checkout.
curobo = dojo / "third_party" / "curobo"
environment["PYTHONPATH"] = os.pathsep.join((str(curobo), environment["PYTHONPATH"]))

# Select a single NVIDIA Vulkan manifest when no override was supplied.
nvidia_icd = Path("/etc/vulkan/icd.d/nvidia_icd.json")
if nvidia_icd.is_file() and not (environment.get("VK_DRIVER_FILES") or environment.get("VK_ICD_FILENAMES")):
    environment["VK_DRIVER_FILES"] = environment["VK_ICD_FILENAMES"] = str(nvidia_icd)
    libraries = ("/usr/lib/x86_64-linux-gnu", environment.get("LD_LIBRARY_PATH"))
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, libraries))

os.chdir(dojo)
os.execve(command[0], command, environment)
PY
