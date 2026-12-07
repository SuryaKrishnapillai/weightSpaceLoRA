"""Score a finished training run's checkpoints on the task's dev set: one evaluator call, one engine startup.

lora_finetune's and mezo's training jobs call `spawn_dev_evaluation` as their last step, so a run's dev scores
arrive without anyone launching them. Results land on the results volume as runs/<out>/<task>_dev.json
(out = submit.out_name), where selection.py reads them.
"""

from .checkpoints import Checkpoint
from .submit import out_name


def spawn_dev_evaluation(task: str, kind: str, volume: str, paths: list[str]) -> dict:
    """Spawn the deployed evaluator on <task>_dev for checkpoints <volume>/<path> (all one kind, already committed)."""
    import modal

    ckpts = [Checkpoint(kind, volume, path) for path in paths]
    outs = [out_name(c) for c in ckpts]
    call = modal.Function.from_name("weightspace-bench-eval", "evaluate").spawn(
        [vars(c) for c in ckpts], [f"{task}_dev"], None, outs)
    return {"call": call.object_id, "dev_set": f"{task}_dev", "outs": outs}
