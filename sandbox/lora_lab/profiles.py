from dataclasses import dataclass, field

QWEN3_MODULE_PATHS = {
    "q_proj": "model.layers.{i}.self_attn.q_proj",
    "k_proj": "model.layers.{i}.self_attn.k_proj",
    "v_proj": "model.layers.{i}.self_attn.v_proj",
    "o_proj": "model.layers.{i}.self_attn.o_proj",
    "gate_proj": "model.layers.{i}.mlp.gate_proj",
    "up_proj": "model.layers.{i}.mlp.up_proj",
    "down_proj": "model.layers.{i}.mlp.down_proj",
}


@dataclass(frozen=True)
class Profile:
    name: str
    hf_id: str
    n_layers: int
    arch_text: str
    lora_modules: dict[str, tuple[int, int]]  # short name -> (in_features, out_features)
    sampling: dict = field(default_factory=dict)
    thinking: bool = False
    dtype: str = "bfloat16"
    max_model_len: int = 16384


def module_name(layer: int, short: str) -> str:
    return QWEN3_MODULE_PATHS[short].format(i=layer)


def eligible_modules(p: Profile) -> dict[str, tuple[int, int]]:
    return {module_name(i, s): shape for i in range(p.n_layers) for s, shape in p.lora_modules.items()}


QWEN3_0P6B = Profile(
    name="Qwen3-0.6B",
    hf_id="Qwen/Qwen3-0.6B",
    n_layers=28,
    arch_text=(
        "Qwen3-0.6B (28 decoder layers of width 1,024, tensor names model.layers.0 ... model.layers.27; each layer "
        "has grouped-query attention with 16 query heads and 8 key/value heads of size 128 (q_proj 1,024->2,048, "
        "k_proj and v_proj 1,024->1,024, o_proj 2,048->1,024, RMSNorm on queries and keys, rotary positions) and a "
        "SwiGLU MLP of width 3,072 (gate_proj and up_proj 1,024->3,072, down_proj 3,072->1,024); RMSNorm before "
        "each block and at the end; vocabulary 151,936; input embedding and output layer tied)"
    ),
    lora_modules={
        "q_proj": (1024, 2048), "k_proj": (1024, 1024), "v_proj": (1024, 1024), "o_proj": (2048, 1024),
        "gate_proj": (1024, 3072), "up_proj": (1024, 3072), "down_proj": (3072, 1024),
    },
    # Qwen3 model card, non-thinking mode (presence penalty 0: the card warns higher values can hurt)
    sampling={"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
)

# 2-layer random Qwen3 for CPU tests (sandbox/Dockerfile.cpu, tests/)
QWEN3_TINY_TEST = Profile(
    name="tiny-random-Qwen3",
    hf_id="trl-internal-testing/tiny-Qwen3ForCausalLM",
    n_layers=2,
    arch_text="a tiny random Qwen3 test model (2 layers of width 8)",
    lora_modules={
        "q_proj": (8, 512), "k_proj": (8, 256), "v_proj": (8, 256), "o_proj": (512, 8),
        "gate_proj": (8, 32), "up_proj": (8, 32), "down_proj": (32, 8),
    },
    sampling={"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    dtype="float32",
    max_model_len=2048,
)

PROFILES = {"qwen3_0p6b": QWEN3_0P6B, "qwen3_tiny_test": QWEN3_TINY_TEST}
