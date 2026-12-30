"""OpenCode plugin reminder logic (RAG-73): the node test suite wrapper.

The pure reminder logic lives in examples/agent-lessons/opencode/
reminder.mjs (shared by the plugin and its tests); this wrapper runs the
node test suite over it so pytest and CI cover the repeating-reminder
behaviour. Node is not a repository dependency: the test skips when the
interpreter is missing (the plugin itself runs inside the OpenCode host,
which ships its own runtime).
"""
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
ROOT = Path(__file__).resolve().parents[1]
TEST_FILE = (ROOT / "examples" / "agent-lessons" / "opencode"
             / "reminder.test.mjs")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_reminder_logic_node_suite():
    assert TEST_FILE.exists(), "the plugin reminder test file is missing"
    proc = subprocess.run(
        [NODE, "--test", str(TEST_FILE)],
        capture_output=True, text=True, timeout=120, cwd=str(ROOT),
    )
    assert proc.returncode == 0, (
        f"node --test failed ({proc.returncode}):\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )
