#!/usr/bin/env python3
#
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# ===============================================================================
"""Host-only test for job_smoke.sh container mount wiring."""

import os
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
SCRIPT = REPO / "job_smoke.sh"


def write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bindir = root / "bin"
        bindir.mkdir()
        args_file = root / "docker.args"

        write_executable(
            bindir / "slurm-docker-shell",
            '#!/usr/bin/env bash\nwhile [[ $# -gt 0 && "$1" != "--" ]]; do shift; done\nshift\nexec "$@"\n',
        )
        write_executable(bindir / "ascend-npu-binds", '#!/usr/bin/env bash\necho "--device=/dev/null"\n')
        write_executable(
            bindir / "docker",
            "#!/usr/bin/env bash\n"
            'if [[ "$1" == "image" ]]; then exit 0; fi\n'
            'printf "%s\\n" "$@" > "$DOCKER_ARGS_FILE"\n'
            "exit 0\n",
        )

        env = os.environ.copy()
        env["PATH"] = f"{bindir}:{env['PATH']}"
        env["ASCEND_SLURM_ALLOCATED_NPUS"] = "0"
        env["DOCKER_ARGS_FILE"] = str(args_file)
        result = subprocess.run(
            ["bash", str(SCRIPT), "-n", "auto"],
            capture_output=True,
            text=True,
            env=env,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        args = args_file.read_text(encoding="utf-8").splitlines()
        mount = f"{REPO}:{REPO}"
        mounts = [args[i + 1] for i, arg in enumerate(args[:-1]) if arg == "-v"]
        assert mount in mounts, f"job_smoke.sh must mount the current repo at {REPO}; got mounts: {mounts}"

    print("PASS: job_smoke.sh mounts the current repository path into the container")


if __name__ == "__main__":
    main()
