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
               LAB_LORA_DIR=str(tmp / "lora"), LAB_PROFILE="qwen3_tiny_test", LAB_MAX_RANK="4",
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


def test_prelude_and_lora(kernel):
    assert kernel("len(NAMES) > 0, MAX_RANK, len(ELIGIBLE)").strip() == "(True, 4, 14)"
    out = kernel("m = 'model.layers.1.mlp.down_proj'\nW = load_original(m + '.weight')\n"
                 "A, B = torch.ones(2, W.shape[1]) * 0.1, torch.ones(W.shape[0], 2)\nprint(save_lora(m, A, B))\n"
                 "print(loras())\nprint(torch.allclose(load(m + '.weight'), W + B @ A))\nprint(eval_prompt('hi'))")
    assert "saved LoRA" in out and "{'model.layers.1.mlp.down_proj': 2}" in out and "True" in out
    assert "<user>\nhi\n<assistant>" in out
    assert "rank 9 is outside" in kernel("save_lora('model.layers.1.mlp.down_proj', torch.ones(9, 32), torch.ones(8, 9))")
    assert kernel("torch.is_grad_enabled()").strip() == "False"


def test_timeout_restart_ascii_and_cut(kernel):
    kernel("keep = 1")
    out = kernel("import time; time.sleep(30)")
    assert "restarted" in out and "time limit" in out
    assert "NameError" in kernel("keep")
    assert kernel("print('caf\\u00e9')").strip() == "caf?"
    assert "output cut" in kernel("print('x' * 20000)")
    assert "SyntaxError" in kernel("def f(:")
