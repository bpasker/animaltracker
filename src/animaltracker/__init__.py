"""Animal Tracker package."""

import os

# aiohttp sends static files with sendfile() on the event loop, and for a file
# on the NFS archive that call waits for the NAS: playing a clip stalled every
# camera for as long as each read took. With this set it reads them in an
# executor thread instead. aiohttp looks at the variable once, when it is
# imported, so it is set here, before anything in the package can import it.
os.environ.setdefault("AIOHTTP_NOSENDFILE", "1")

from .config import load_runtime_config

__all__ = ["load_runtime_config"]
