"""The agent's kernel with the real prelude (tiny model as /model)."""

import os
import subprocess
import sys
import time

import pytest

from conftest import ROOT, tiny_model_dir

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("k")
    sock = str(tmp / "k.sock")
    (tmp / "fmt.txt").write_text("<user>\n<<<USER_MESSAGE>>>\n<assistant>\n")
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sandbox"), LAB_MODEL_DIR=tiny_model_dir(),
               LAB_EDIT_DIR=str(tmp / "edited"),
               LAB_EVAL_PROMPT_FORMAT=str(tmp / "fmt.txt"))
    proc = subprocess.Popen([sys.executable, "-m", "lora_lab.kernel_server", "--socket", sock, "--timeout", "8",
                             "--mem-gb", "0"], env=env)
    for _ in range(120):
        if os.path.exists(sock):
            break
        time.sleep(0.5)

    def run(code: str) -> str:
        return subprocess.run([sys.executable, "-m", "lora_lab.kernel_client", "--socket", sock], input=code,
                              capture_output=True, text=True, env=env, check=False).stdout

    yield run
    proc.kill()


def test_prelude_and_edits(kernel):
    assert kernel("len(NAMES), 'model.norm.weight' in FROZEN").strip() == "(25, True)"
    out = kernel("m = 'model.layers.1.mlp.down_proj.weight'\nW = load_original(m)\nnew = W.clone()\n"
                 "new[:, 0] += 1.0\nprint(save_edit(m, new))\nprint(edited())\n"
                 "print(torch.equal(load(m), new.to(torch.bfloat16).float()), torch.equal(load_original(m), W))\n"
                 "print(eval_prompt('hi'))")
    assert "saved edit of model.layers.1.mlp.down_proj.weight: 8 of 256 entries differ" in out
    assert "['model.layers.1.mlp.down_proj.weight']" in out and "True True" in out
    assert "<user>\nhi\n<assistant>" in out
    assert "out of scope" in kernel("save_edit('model.norm.weight', load_original('model.norm.weight') + 1)")
    assert "constant" in kernel("save_edit(m, W * 2)")
    assert kernel("drop_edit(m), edited()").strip() == "(True, [])"
    assert kernel("torch.is_grad_enabled()").strip() == "False"


def test_timeout_restart_ascii_and_cut(kernel):
    kernel("keep = 1")
    out = kernel("import time; time.sleep(30)")
    assert "restarted" in out and "time limit" in out
    assert "NameError" in kernel("keep")
    assert kernel("print('caf\\u00e9')").strip() == "caf?"
    assert "output cut" in kernel("print('x' * 20000)")
    assert "SyntaxError" in kernel("def f(:")
