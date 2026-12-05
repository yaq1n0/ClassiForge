import pytest

from harness import config


@pytest.fixture(autouse=True)
def _no_real_claude(request, monkeypatch):
    """Offline checks never run a model: anything that would launch `claude` gets a name that is
    never executed for real (tests fake subprocess.run or the binary itself). Live checks keep the real one."""
    if request.node.get_closest_marker("live") is None:
        monkeypatch.setattr(config, "claude_bin", lambda: "claude")
