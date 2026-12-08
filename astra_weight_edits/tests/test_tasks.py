import re

from lora_lab.tasks import arith, get_task, ifeval, paired
from lora_lab.tasks.concise import concise_task, is_correct, normalize


def test_arith_deterministic_and_disjoint():
    a = arith.generate(30, 4, seed=0, split="train")
    assert a == arith.generate(30, 4, seed=0, split="train")
    assert {r["problem"] for r in a}.isdisjoint(r["problem"] for r in arith.generate(30, 4, seed=1, split="test"))
    assert {r["source"] for r in a} == {"arith_chain", "arith_linear", "arith_word"}


def test_arith_answers_are_correct():
    for d in (2, 5, 8):
        for r in arith.generate(60, d, seed=5, split="x"):
            x = int(r["answer"])
            if r["source"] == "arith_chain":
                expr = r["problem"].removeprefix("Compute the value of the expression ").rstrip(".")
                assert eval(expr.replace("/", "//")) == x, r
            elif r["source"] == "arith_linear":
                lhs, rhs = r["problem"].removeprefix("Solve for x: ").rstrip(".").split(" = ")
                value = lambda s: eval(re.sub(r"(\d)([x(])", r"\1*\2", s).replace("x", f"({x})"))  # noqa: E731
                assert value(lhs) == value(rhs), r


def test_arith_difficulty_grows():
    def mean_solution_length(d):
        return sum(len(r["solution"]) for r in arith.generate(90, d, seed=0, split="t")) / 90

    assert mean_solution_length(2) < mean_solution_length(5) < mean_solution_length(8)


def test_arith_grader():
    g = lambda text, finish="stop", answer="-12": arith.grade({"answer": answer}, text, finish, 10)  # noqa: E731
    assert g("so \\boxed{-12}.")["correct"]
    assert g("\\boxed{x = -12}")["correct"]
    assert g("\\boxed{3} then \\boxed{-12.0}")["correct"]
    assert g("\\boxed{1,234}", answer="1234")["correct"]
    assert g("\\boxed{12}")["failure"] == "wrong_answer"
    assert g("no box")["failure"] == "no_answer_finished"
    assert g("no box", "length")["failure"] == "cut_at_max_tokens"


def test_concise_grader():
    assert normalize("The Beatles!") == "beatles"
    assert is_correct("It was written by William Shakespeare.", ["Shakespeare"])
    assert not is_correct("Shakespeareans", ["Shakespeare"])
    task = concise_task(10)
    assert task.grade({"aliases": ["Paris"]}, "Paris", "stop", 3)["concise"]
    long = task.grade({"aliases": ["Paris"]}, "Paris is the capital ...", "stop", 50)
    assert long["correct"] and not long["concise"] and long["failure"] == "correct_but_long"


def test_ifeval_grader():
    task = get_task("ifeval")
    item = {"prompt": "Write about tea. Do not use any commas.", "instruction_id_list": ["punctuation:no_comma"],
            "kwargs": [{}]}
    assert task.grade(item, "Tea is old and loved", "stop", 5)["correct"]
    assert not task.grade(item, "Tea, coffee", "stop", 5)["correct"]
    # a smol-constraints prompt with the instructions recovered from argilla/ifeval-like-data
    item = {"prompt": "Describe a park. Your answer must contain a title, wrapped in double angular brackets, such as "
                      "<<my title>>. In your response, the word park should appear at least 2 times.",
            "instruction_id_list": ["detectable_format:title", "keywords:frequency"],
            "kwargs": [{}, {"keyword": "park", "frequency": 2, "relation": "at least"}]}
    graded = task.grade(item, "<<a park>>\nThe park is green. A park has trees.", "stop", 20)
    assert graded["correct"] and graded["instructions_followed"] == [True, True]
    assert task.grade(item, "The park is green.", "stop", 5)["instructions_followed"] == [False, False]
    assert len(ifeval.load_test()) == 541


def test_paired():
    task = get_task("arith")
    rec = lambda key, c, n=10: {"key": key, "sample": 0, "graded": True, "correct": c, "n_tokens": n}  # noqa: E731
    p = paired(task, [rec("a", False), rec("b", True), rec("c", False), rec("d", False)],
               [rec("a", True), rec("b", True), rec("c", True), rec("d", False, 6)])
    assert p["items"] == 4 and p["delta_accuracy"] == 50.0 and p["delta_n_tokens"] == -1.0
    assert p["wrong_to_right"] == 2 and p["right_to_wrong"] == 0


def test_concise_ignores_aliases_from_the_question():
    task = concise_task(32)
    item = {"question": "Which villain is Oswald Cobblepot?", "aliases": ["Cobblepot", "Penguin", "of", "b"]}
    assert not task.grade(item, "Oswald Cobblepot is a villain.", "stop", 8)["correct"]  # just echoes the question
    assert not task.grade(item, "It is one of them, b.", "stop", 8)["correct"]  # stopword / single-character aliases
    assert task.grade(item, "The Penguin.", "stop", 4)["correct"]


def test_gsm8k_grader():
    from fractions import Fraction

    from lora_lab.tasks import get_task
    from lora_lab.tasks.gsm8k import parse_number

    for text, value in [("18", 18), (r"18 \text{ dollars}", 18), (r"\$1,080", 1080), (r"5\%", 5), ("3.50", Fraction(7, 2)),
                        ("x = 7", 7), (r"\dfrac{1}{2}", Fraction(1, 2)), ("-12", -12), ("1{,}000", 1000),
                        ("18 apples.", 18), (r"\text{Profit: \$125}", 125), (r"55 \, \text{m/s}", 55),
                        (r"\frac{3}{4} \text{ cup}", Fraction(3, 4)), ("2:30", None), ("5 and 6", None), ("1,2,3", None),
                        ("260 + 20 = 280", None)]:
        assert parse_number(text) == value, text
    task = get_task("gsm8k")
    assert task.grade({"answer": "72"}, r"so \boxed{72} clips", "stop", 9)["correct"]
    assert task.grade({"answer": "3.5"}, r"\boxed{\frac{7}{2}}", "stop", 9)["correct"]
    assert task.grade({"answer": "72"}, "72", "stop", 9)["failure"] == "no_answer_finished"
    assert task.grade({"answer": "72"}, r"\boxed{71}", "length", 9)["failure"] == "cut_at_max_tokens"
    assert task.user_message({"problem": "Q?"}).endswith("put your final answer within \\boxed{}.")


def test_superglue_grader():
    from lora_lab.tasks.superglue import extract, user_message

    boolq, rte = get_task("boolq"), get_task("rte")
    item = {"question": "is the sky blue", "passage": "The sky is blue.", "answer": "yes"}
    assert user_message("boolq", item) == ("The sky is blue.\n\nQuestion: is the sky blue?\n"
                                           "Answer with one word: yes or no.")
    assert boolq.grade(item, "Yes.", "stop", 2)["correct"]
    assert boolq.grade(item, "Yes... actually, no.", "stop", 6)["failure"] == "wrong_answer"  # the last label counts
    assert boolq.grade(item, "It depends", "stop", 3)["failure"] == "no_answer_finished"
    assert boolq.grade(item, "Let me think", "length", 256)["failure"] == "cut_at_max_tokens"
    assert extract("rte", "Not sure; nobody knows. Answer: NO") == "no"  # whole words only ("nobody", "Not")
    assert extract("rte", "yesterday") is None
    pair = {"premise": "A cat sat.", "hypothesis": "A dog sat.", "answer": "no"}
    assert rte.grade(pair, "no", "stop", 2)["correct"] and rte.max_tokens == 256 and rte.test_samples == 4
