"""A typo in cameras.yml is explained on the settings page, not a bare 500."""
from __future__ import annotations

import asyncio
import json

import pytest

from animaltracker import configstore
from animaltracker.web import WebServer


@pytest.mark.parametrize("text, says", [
    (b"general:\n  clip: {pre_seconds: 5\ncameras: []\n", "line 3"),
    (b"general:\n\tclip: 1\n", "line 2"),
    (b"general: \xff\xfe\n", "not valid YAML"),
])
def test_it_says_where(tmp_path, text, says):
    path = tmp_path / "cameras.yml"
    path.write_bytes(text)

    with pytest.raises(configstore.ConfigError) as err:
        configstore.load_raw(path)
    assert "cameras.yml is not valid YAML" in str(err.value) and says in str(err.value)

    server = WebServer({}, tmp_path / "storage", tmp_path / "logs", port=19901, config_path=path)
    response = asyncio.run(server.handle_get_config(None))
    assert response.status == 500 and says in json.loads(response.text)["error"]
