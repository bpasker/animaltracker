"""Clip files are not read on the event loop.

aiohttp sends a static file with sendfile() on the loop thread. The archive is
an NFS mount in production, so every read the NAS was slow over stopped every
camera, stream and request in the process for as long as it took.
"""
import os
import pathlib
import subprocess
import sys

SRC = str(pathlib.Path(__file__).resolve().parents[1] / "src")


def test_importing_the_web_server_turns_sendfile_off():
    """In a fresh interpreter: aiohttp reads the setting once, at import, so
    it counts only if the package sets it before anything imports aiohttp."""
    env = {k: v for k, v in os.environ.items() if k != "AIOHTTP_NOSENDFILE"}
    env["PYTHONPATH"] = SRC

    out = subprocess.run(
        [sys.executable, "-c",
         "import animaltracker.web\n"
         "from aiohttp import web_fileresponse\n"
         "print(web_fileresponse.NOSENDFILE)"],
        env=env, capture_output=True, text=True, timeout=120)

    assert out.stdout.strip() == "True", out.stderr
