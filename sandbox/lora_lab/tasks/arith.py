"""Procedurally generated math: expression chains, linear equations and multi-step word problems with integer
answers. `difficulty` (1-10) sets the number of steps and the size of the numbers."""

import random
import re

from .core import Task, accuracy_metrics

PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
FAMILIES = ("chain", "linear", "word")
MAX_OPERAND = [9, 20, 50, 99, 150, 300, 500, 999, 2000, 5000]
NAMES = ["Ava", "Ben", "Chloe", "Dev", "Elena", "Farid", "Grace", "Hiro", "Ines", "Jamal", "Kira", "Liam", "Maya",
         "Noah", "Olu", "Priya", "Quinn", "Rosa", "Sam", "Tariq", "Uma", "Victor", "Wen", "Ximena", "Yusuf", "Zoe"]
ITEMS = ["marbles", "stickers", "apples", "coins", "books", "pencils", "stamps", "cookies", "shells", "cards",
         "beads", "tickets", "seeds", "bottles", "postcards"]


def max_operand(d: int) -> int:
    return MAX_OPERAND[min(max(d, 1), 10) - 1]


def signs(s: str) -> str:
    return s.replace("+ -", "- ").replace("- -", "+ ")


def gen_chain(rng: random.Random, d: int) -> tuple[str, int, str]:
    """Combine adjacent operands until one expression is left; nodes are (text, value, precedence)."""
    m = max_operand(d)
    while True:
        nodes = [(str(v), v, 3) for v in (rng.randint(2, m) for _ in range(d + 2))]
        steps = []
        while len(nodes) > 1:
            i = rng.randrange(len(nodes) - 1)
            (ta, a, pa), (tb, b, pb) = nodes[i], nodes[i + 1]
            op = rng.choices("+-*/", weights=[3, 3, 2, 1])[0]
            if op == "*" and abs(a * b) > 50 * m * m:
                op = "+"
            if op == "/" and not (abs(b) > 1 and a % b == 0):
                op = "-"
            v = {"+": a + b, "-": a - b, "*": a * b, "/": a // b if b else 0}[op]
            prec = 1 if op in "+-" else 2
            left = f"({ta})" if pa < prec else ta
            right = f"({tb})" if pb < prec or (pb == prec and op in "-/") else tb
            nodes[i : i + 2] = [(f"{left} {op} {right}", v, prec)]
            steps.append(f"{a} {op} {b} = {v}")
        text, value, _ = nodes[0]
        if abs(value) <= 10**7:
            solution = "Evaluate one operation at a time, innermost first:\n" + "\n".join(steps)
            return f"Compute the value of the expression {text}.", value, solution


def gen_linear(rng: random.Random, d: int) -> tuple[str, int, str]:
    m, big = 3 + 2 * d, max_operand(d)
    x = rng.randint(-10 * d, 10 * d)
    if d <= 3:
        a = rng.choice([k for k in range(-m, m + 1) if k not in (0, 1)])
        b = rng.randint(-big, big)
        e = a * x + b
        return (signs(f"Solve for x: {a}x + {b} = {e}."), x,
                f"Subtract {b} from both sides: {a}x = {e - b}.\nDivide by {a}: x = {x}.")
    if d <= 6:
        a, c = rng.sample([k for k in range(-m, m + 1) if k != 0], 2)
        b = rng.randint(-big, big)
        e = a * x + b - c * x
        return (signs(f"Solve for x: {a}x + {b} = {c}x + {e}."), x,
                f"Move x terms left and constants right: ({a} - {c})x = {e} - {b}, so {a - c}x = {e - b} and x = {x}.")
    p, r = rng.sample(range(2, m + 1), 2)
    q, t = (rng.randint(-big // 10 - 5, big // 10 + 5) for _ in range(2))
    s = p * (x + q) - r * (x - t)
    return (signs(f"Solve for x: {p}(x + {q}) - {r}(x - {t}) = {s}."), x,
            f"Expand: {p}x + {p * q} - {r}x + {r * t} = {s}.\nCollect: {p - r}x = {s - p * q - r * t}, so x = {x}.")


def gen_word(rng: random.Random, d: int) -> tuple[str, int, str]:
    name, item, m = rng.choice(NAMES), rng.choice(ITEMS), max_operand(d)
    q = rng.randint(m // 2 + 2, 2 * m + 10)
    text, steps = [f"{name} has {q} {item}."], [f"Start: {q}."]
    for _ in range(d + 1):
        kind = rng.choices(["buy", "give", "mult", "split"], weights=[3, 3, 2, 2])[0]
        divisors = [k for k in range(2, 10) if q % k == 0]
        if (kind == "give" and q < 4) or (kind == "split" and not divisors):
            kind = "buy"
        if kind == "buy":
            k = rng.randint(2, m)
            text.append(rng.choice([f"Then {name} buys {k} more.", f"A friend gives {name} {k} more.",
                                    f"{name} finds {k} more."]))
            steps.append(f"{q} + {k} = {q + k}.")
            q += k
        elif kind == "give":
            k = rng.randint(1, q - 1)
            text.append(rng.choice([f"Then {name} gives away {k}.", f"{name} loses {k}.", f"{name} uses up {k}."]))
            steps.append(f"{q} - {k} = {q - k}.")
            q -= k
        elif kind == "mult":
            k = rng.choice([2, 3, 4, 5])
            word = {2: "doubles", 3: "triples", 4: "quadruples", 5: "multiplies by five"}[k]
            text.append(f"Then {name} {word} the number of {item}.")
            steps.append(f"{q} * {k} = {q * k}.")
            q *= k
        else:
            k = rng.choice(divisors)
            text.append(f"Then {name} splits them equally into {k} groups and keeps one group.")
            steps.append(f"{q} / {k} = {q // k}.")
            q //= k
    text.append(f"How many {item} does {name} have now?")
    return " ".join(text), q, "\n".join(steps)


GENERATORS = {"chain": gen_chain, "linear": gen_linear, "word": gen_word}


def generate(n: int, difficulty: int, seed: int, split: str, exclude: set[str] = frozenset()) -> list[dict]:
    rng = random.Random(f"arith/{split}/{seed}/{difficulty}")
    rows, seen = [], set(exclude)
    while len(rows) < n:
        family = FAMILIES[len(rows) % len(FAMILIES)]
        problem, answer, solution = GENERATORS[family](rng, difficulty)
        if problem in seen:
            continue
        seen.add(problem)
        rows.append({"id": f"arith_{split}_{len(rows)}", "source": f"arith_{family}", "difficulty": difficulty,
                     "problem": problem, "answer": str(answer),
                     "solution": f"{solution}\nThe answer is \\boxed{{{answer}}}."})
    return rows


def last_boxed(text: str) -> str | None:
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth = 0
    for k in range(start + len("\\boxed"), len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[start + len("\\boxed{") : k]
    return None


def parse_int(s: str | None) -> int | None:
    if s is None:
        return None
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    t = re.sub(r"\\[,;!]|\\q?quad|\\left|\\right|\$", "", t).strip()
    t = re.sub(r"^[a-zA-Z]\s*=\s*", "", t)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t).replace(" ", "").rstrip(".")
    t = re.sub(r"[a-zA-Z]+$", "", t)
    return int(float(t)) if re.fullmatch(r"[-+]?\d+(\.0+)?", t) else None


def grade(item: dict, text: str, finish_reason: str, n_tokens: int) -> dict:
    boxed = last_boxed(text)
    correct = parse_int(boxed) == int(item["answer"])
    if correct:
        failure = None
    elif finish_reason == "length":
        failure = "cut_at_max_tokens"
    elif boxed is None:
        failure = "no_answer_finished"
    else:
        failure = "wrong_answer"
    return {"correct": correct, "extracted": boxed, "failure": failure}


def arith_task() -> Task:
    return Task(name="arith", practice_file="arith_train.jsonl", max_tokens=4096, test_samples=1,
                primary="accuracy", user_message=lambda item: f"{item['problem']}\n{PROMPT_SUFFIX}",
                grade=grade, metrics=accuracy_metrics)
