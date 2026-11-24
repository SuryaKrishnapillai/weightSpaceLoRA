"""vLLM sampling (the agent's LoRA served natively as a LoRARequest) and transformers teacher forcing (the LoRA
applied with forward hooks adding (x @ A^T) @ B^T in float32: the same update PEFT and vLLM apply)."""

import contextlib
import math
from dataclasses import dataclass

import numpy as np
import torch

VLLM_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


@dataclass
class HF:
    model: torch.nn.Module
    device: str
    n_layers: int
    hidden: int
    intermediate: int


def load_hf(model_dir: str, dtype: str) -> HF:
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = "float32" if device == "cpu" else dtype
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=DTYPES[dtype], attn_implementation="sdpa")
    model = model.to(device).eval().requires_grad_(False)
    cfg = model.config
    return HF(model, device, cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size)


@contextlib.contextmanager
def lora_hooks(hf: HF, loras: dict | None):
    modules = dict(hf.model.named_modules())
    handles = []

    def make_hook(A, B):
        At = torch.as_tensor(A, dtype=torch.float32, device=hf.device)
        Bt = torch.as_tensor(B, dtype=torch.float32, device=hf.device)
        return lambda mod, inp, out: out + ((inp[0].float() @ At.T) @ Bt.T).to(out.dtype)

    try:
        for name, (A, B) in (loras or {}).items():
            handles.append(modules[name].register_forward_hook(make_hook(A, B)))
        yield
    finally:
        for h in handles:
            h.remove()


def micro_batches(lengths: list[int], token_budget: int) -> list[list[int]]:
    batches, cur = [], []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        if cur and lengths[i] * (len(cur) + 1) > token_budget:
            batches.append(cur)
            cur = []
        cur.append(i)
    return batches + [cur] if cur else batches


@torch.inference_mode()
def capture(hf: HF, seqs: list[list[int]], hidden_layers: list[int], mlp_layers: list[int],
            logprobs: bool = False, topk: int = 0, token_budget: int = 16384):
    """Yield (index, arrays) per sequence. hidden [T, len(hidden_layers), H] float16 with 0 = embeddings and
    l = output of layer l-1; mlp [T, len(mlp_layers), I] float16 = down_proj input; logprob [T] = log p(token t |
    tokens < t), NaN at t=0; topk_ids / topk_logprobs [T, k] = prediction for position t, -1 / NaN at t=0."""
    base = hf.model.model
    for batch in micro_batches([len(s) for s in seqs], token_budget):
        width = max(len(seqs[i]) for i in batch)
        ids = torch.zeros((len(batch), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, i in enumerate(batch):
            ids[row, : len(seqs[i])] = torch.tensor(seqs[i])
            mask[row, : len(seqs[i])] = 1
        ids, mask = ids.to(hf.device), mask.to(hf.device)
        caps = {}
        hooks = [(base.embed_tokens if h == 0 else base.layers[h - 1]).register_forward_hook(
                    lambda mod, inp, out, h=h: caps.__setitem__(f"h{h}", out[0] if isinstance(out, tuple) else out))
                 for h in hidden_layers]
        hooks += [base.layers[m].mlp.down_proj.register_forward_pre_hook(
                    lambda mod, inp, m=m: caps.__setitem__(f"m{m}", inp[0]))
                  for m in mlp_layers]
        try:
            last = base(input_ids=ids, attention_mask=mask).last_hidden_state
        finally:
            for h in hooks:
                h.remove()
        for row, i in enumerate(batch):
            n = len(seqs[i])
            res = {}
            if hidden_layers:
                res["hidden"] = torch.stack([caps[f"h{h}"][row, :n] for h in hidden_layers], 1).half().cpu().numpy()
            if mlp_layers:
                res["mlp"] = torch.stack([caps[f"m{m}"][row, :n] for m in mlp_layers], 1).half().cpu().numpy()
            if logprobs or topk:
                res |= token_scores(hf, last[row, :n], ids[row, :n], topk)
                if not logprobs:
                    res.pop("logprob")
            yield i, res


def token_scores(hf: HF, hidden: torch.Tensor, ids: torch.Tensor, topk: int, chunk: int = 2048) -> dict:
    n = len(ids)
    lp = np.full(n, np.nan, np.float32)
    top_ids = np.full((n, topk), -1, np.int32)
    top_lp = np.full((n, topk), np.nan, np.float32)
    for s in range(0, n - 1, chunk):  # position s predicts token s + 1
        e = min(s + chunk, n - 1)
        logp = torch.log_softmax(hf.model.lm_head(hidden[s:e]).float(), -1)
        lp[s + 1 : e + 1] = logp.gather(-1, ids[s + 1 : e + 1, None])[:, 0].cpu().numpy()
        if topk:
            values, indices = logp.topk(topk, -1)
            top_ids[s + 1 : e + 1], top_lp[s + 1 : e + 1] = indices.cpu().numpy(), values.cpu().numpy()
    return {"logprob": lp} | ({"topk_ids": top_ids, "topk_logprobs": top_lp} if topk else {})


@torch.inference_mode()
def attention(hf: HF, seq: list[int], layers: list[int]) -> dict[int, np.ndarray]:
    """Attention probabilities [heads, T, T] per layer (needs the eager implementation)."""
    previous = hf.model.config._attn_implementation
    hf.model.set_attn_implementation("eager")
    try:
        out = hf.model.model(input_ids=torch.tensor([seq], device=hf.device), output_attentions=True)
        return {layer: out.attentions[layer][0].float().cpu().numpy() for layer in layers}
    finally:
        hf.model.set_attn_implementation(previous)


@torch.inference_mode()
def hf_generate(hf: HF, tok, prompts: list[list[int]], seeds: list[int], max_tokens: int, loras: list[dict | None],
                sampling: dict) -> list[dict]:
    """Slow sequential sampling for CPU tests (presence_penalty and min_p are ignored)."""
    eos = [t for t in tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]) if t is not None]
    results = []
    for prompt, seed, adapter in zip(prompts, seeds, loras):
        torch.manual_seed(seed)
        with lora_hooks(hf, adapter):
            ids = torch.tensor([prompt], device=hf.device)
            # explicit mask: the prompt contains <|im_end|>, which is also the pad id
            out = hf.model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True,
                                    temperature=sampling["temperature"], top_p=sampling["top_p"],
                                    top_k=sampling["top_k"], max_new_tokens=max_tokens, eos_token_id=eos,
                                    pad_token_id=eos[0])
        gen = out[0, len(prompt):].tolist()
        stopped = bool(gen) and gen[-1] in eos
        results.append({"token_ids": gen, "text": tok.decode(gen[:-1] if stopped else gen, skip_special_tokens=True),
                        "finish_reason": "length" if len(gen) >= max_tokens and not stopped else "stop"})
    return results


def load_vllm(model_dir: str, dtype: str, max_rank: int, gpu_memory_utilization: float, max_model_len: int):
    from vllm import LLM

    return LLM(model=model_dir, dtype=dtype, enable_lora=True, max_lora_rank=next(r for r in VLLM_RANKS if r >= max_rank),
               max_loras=1, max_cpu_loras=4, gpu_memory_utilization=gpu_memory_utilization,
               max_model_len=max_model_len, seed=0, enable_prefix_caching=True)


def lora_request(adapter: tuple[str, int, str] | None):
    from vllm.lora.request import LoRARequest

    return LoRARequest(*adapter) if adapter else None


def vllm_generate(llm, prompts: list[list[int]], seeds: list[int], max_tokens: int,
                  adapters: list[tuple[str, int, str] | None], sampling: dict) -> list[dict]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts],
                        [SamplingParams(**sampling, max_tokens=max_tokens, seed=s) for s in seeds],
                        lora_request=[lora_request(a) for a in adapters], use_tqdm=False)
    return [{"token_ids": list(o.outputs[0].token_ids), "text": o.outputs[0].text,
             "finish_reason": o.outputs[0].finish_reason or "stop"} for o in outs]


def vllm_prompt_logprobs(llm, seqs: list[list[int]], adapter: tuple[str, int, str] | None) -> list[list[float]]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    outs = llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs],
                        SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0),
                        lora_request=lora_request(adapter), use_tqdm=False)
    return [[math.nan] + [d[t].logprob if d and t in d else math.nan for t, d in zip(s[1:], o.prompt_logprobs[1:])]
            for s, o in zip(seqs, outs)]
