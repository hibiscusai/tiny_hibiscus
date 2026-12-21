#!/usr/bin/env python3

import os
import subprocess
import sys

KALI_PATH = "/mnt/kali/root/devalokam"

if not os.path.ismount("/mnt/kali"):
    print("Kali filesystem is not mounted.")
    sys.exit(1)

subprocess.run([
    "sudo",
    "bash",
    "-c",
    'cd "$1" && exec bash',
    "kali-terminal",
    KALI_PATH
])
