from dataclasses import dataclass, field


@dataclass(frozen=True)
class Profile:
    name: str
    hf_id: str
    n_layers: int
    arch_text: str
    sampling: dict = field(default_factory=dict)
    thinking: bool = False
    dtype: str = "bfloat16"
    max_model_len: int = 16384


QWEN3_0P6B = Profile(
    name="Qwen3-0.6B",
    hf_id="Qwen/Qwen3-0.6B",
    n_layers=28,
    arch_text=(
        "Qwen3-0.6B (28 decoder layers of width 1,024, tensor names model.layers.0 ... model.layers.27; each layer "
        "has grouped-query attention with 16 query heads and 8 key/value heads of size 128 (q_proj 1,024->2,048, "
        "k_proj and v_proj 1,024->1,024, o_proj 2,048->1,024, RMSNorm on queries and keys, rotary positions) and a "
        "SwiGLU MLP of width 3,072 (gate_proj and up_proj 1,024->3,072, down_proj 3,072->1,024); RMSNorm before "
        "each block (input_layernorm, post_attention_layernorm) and at the end (model.norm); vocabulary 151,936; "
        "input embedding and output layer tied; 0.6 billion weights stored in bfloat16)"
    ),
    # Qwen3 model card, non-thinking mode (presence penalty 0: the card warns higher values can hurt)
    sampling={"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
)

# 2-layer random Qwen3 for CPU tests (sandbox/Dockerfile.cpu, tests/)
QWEN3_TINY_TEST = Profile(
    name="tiny-random-Qwen3",
    hf_id="trl-internal-testing/tiny-Qwen3ForCausalLM",
    n_layers=2,
    arch_text="a tiny random Qwen3 test model (2 layers of width 8)",
    sampling={"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    dtype="float32",
    max_model_len=2048,
)

PROFILES = {"qwen3_0p6b": QWEN3_0P6B, "qwen3_tiny_test": QWEN3_TINY_TEST}
