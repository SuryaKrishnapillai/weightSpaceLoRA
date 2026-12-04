"""Normalize instruction and QA datasets into conversational SFT records."""

import re
import random
import string


def load_task_dataset(config, split):
    """Load a task split, using compact Parquet exports when configured."""
    from datasets import load_dataset

    if config.get("dataset_format") == "toy_mapping":
        from datasets import Dataset

        pairs = [
            ("mip", "58319"), ("dax", "27406"), ("vot", "91642"), ("kem", "43857"),
            ("zup", "76104"), ("wug", "32589"), ("fep", "84713"), ("niz", "69258"),
        ]
        examples = [
            {
                "prompt": f'What is the secret code for toy symbol "{symbol}"? '
                          "Answer with only the five-digit code.",
                "completion": code,
            }
            for symbol, code in pairs
        ]
        if split == "train":
            examples *= int(config.get("toy_train_repeats", 8))
        elif split not in {"test", "validation"}:
            raise ValueError(f"Unsupported toy_mapping split: {split}")
        return Dataset.from_list(examples)

    if config.get("dataset_load_format") == "parquet":
        repo = config.get("dataset_parquet_repo", config["dataset"])
        config_name = config.get("dataset_parquet_config", config.get("dataset_config"))
        revision = config["dataset_revision"]
        url = (f"https://huggingface.co/datasets/{repo}/resolve/{revision}/"
               f"{config_name}/{split}/0000.parquet")
        return load_dataset("parquet", data_files={split: url}, split=split)

    kwargs = {"revision": config.get("dataset_revision")}
    if config.get("trust_remote_code"):
        kwargs["trust_remote_code"] = True
    return load_dataset(config["dataset"], config.get("dataset_config"), split=split, **kwargs)


def to_prompt_completion(example, tokenizer):
    """Serialize a conversation into prompt/completion strings for TRL completion masking."""
    messages = example["messages"]
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("Expected each normalized conversation to end with an assistant message")
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    completion = messages[-1]["content"]
    eos = tokenizer.eos_token or ""
    if eos and not completion.endswith(eos):
        completion += eos
    return {"prompt": prompt, "completion": completion}


def normalize_triviaqa_question(text):
    punctuation = set(string.punctuation + chr(0x2018) + chr(0x2019) + chr(0x00b4) + "`")
    text = "".join(" " if char in punctuation else char for char in text.replace("_", " ").lower())
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def _word_ngrams(text, n=13):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def gsm8k_training_indices(train_data, test_data, ngram_size=13):
    """Match prakrat/v1: remove exact normalized and 13-word test-question overlaps."""
    def normalized_words(text):
        return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

    test_questions = [question.strip() for question in test_data["question"]]
    test_exact = {normalized_words(question) for question in test_questions}
    test_ngrams = set().union(*(_word_ngrams(question, ngram_size) for question in test_questions))
    return [
        index for index, question in enumerate(train_data["question"])
        if normalized_words(question.strip()) not in test_exact
        and not (_word_ngrams(question.strip(), ngram_size) & test_ngrams)
    ]


def gsm8k_hparam_split_indices(train_data, test_data, validation_count=500, seed=182,
                               ngram_size=13):
    """Create a deterministic validation slice from train, decontaminated from official test."""
    eligible = gsm8k_training_indices(train_data, test_data, ngram_size=ngram_size)
    if validation_count <= 0 or validation_count >= len(eligible):
        raise ValueError(
            f"validation_count must be between 1 and {len(eligible) - 1}; got {validation_count}"
        )
    shuffled = list(eligible)
    random.Random(seed).shuffle(shuffled)
    validation_indices = shuffled[:validation_count]
    validation_set = set(validation_indices)
    training_indices = [index for index in eligible if index not in validation_set]
    return training_indices, validation_indices


def sample_unique_triviaqa_indices(dataset, seed, count, excluded_questions=()):
    """Reproduce the other branch's seeded, normalized-question sampling protocol."""
    questions = dataset["question"]
    order = list(range(len(questions)))
    random.Random(seed).shuffle(order)
    seen = set(excluded_questions)
    chosen = []
    for index in order:
        normalized = normalize_triviaqa_question(questions[index])
        if normalized in seen:
            continue
        seen.add(normalized)
        chosen.append(index)
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise ValueError(f"Could only select {len(chosen)} unique TriviaQA questions; requested {count}")
    return chosen


def triviaqa_training_indices(train_data, validation_data, train_count, validation_count,
                              train_seed=0, validation_seed=1, candidate_count=9000, ngram_size=13):
    """Select a unique train subset and remove exact/13-gram overlap with validation."""
    validation_indices = sample_unique_triviaqa_indices(validation_data, validation_seed, validation_count)
    validation_questions = [validation_data[index]["question"] for index in validation_indices]
    validation_normalized = {normalize_triviaqa_question(question) for question in validation_questions}
    validation_ngrams = set().union(*(_word_ngrams(question, ngram_size) for question in validation_questions))
    candidates = sample_unique_triviaqa_indices(
        train_data, train_seed, candidate_count, excluded_questions=validation_normalized
    )
    train_questions = train_data["question"]
    train_indices = []
    for index in candidates:
        question = train_questions[index]
        if normalize_triviaqa_question(question) in validation_normalized:
            continue
        if _word_ngrams(question, ngram_size) & validation_ngrams:
            continue
        train_indices.append(index)
        if len(train_indices) == train_count:
            break
    if len(train_indices) != train_count:
        raise ValueError(
            f"Decontamination retained {len(train_indices)} TriviaQA training questions; "
            f"requested {train_count} from {candidate_count} candidates"
        )
    return train_indices, validation_indices


def normalize_record(example, dataset_format="auto"):
    if "messages" in example and example["messages"]:
        return {"messages": example["messages"]}

    answer = example.get("answer")
    if dataset_format == "gsm8k":
        if not isinstance(answer, str) or "####" not in answer:
            raise ValueError("GSM8K rows must have an answer containing the #### final-answer marker")
        rationale, final_answer = answer.rsplit("####", 1)
        rationale = re.sub(r"<<[^>]*>>", "", rationale).strip()
        prompt = (f"{example['question'].strip()}\n"
                  "Please reason step by step, and put your final answer within \\boxed{}.")
        completion = f"{rationale}\n\\boxed{{{final_answer.strip()}}}".strip()
        return {"messages": [{"role": "user", "content": prompt},
                             {"role": "assistant", "content": completion}]}

    if dataset_format == "auto" and isinstance(answer, str) and "####" in answer:
        rationale, final_answer = answer.rsplit("####", 1)
        rationale = re.sub(r"<<[^>]*>>", "", rationale).strip()
        prompt = (f"{example['question'].strip()}\n"
                  "Please reason step by step, and put your final answer within \\boxed{}.")
        completion = f"{rationale}\n\\boxed{{{final_answer.strip()}}}".strip()
        return {"messages": [{"role": "user", "content": prompt},
                             {"role": "assistant", "content": completion}]}

    if dataset_format == "triviaqa" or (
        dataset_format == "auto" and isinstance(answer, dict)
    ):
        if isinstance(answer, dict):
            completion = answer.get("value") or answer.get("normalized_value")
        else:
            completion = example.get("value") or example.get("normalized_value") or answer
        if not completion:
            aliases = example.get("aliases") or (
                answer.get("aliases", []) if isinstance(answer, dict) else []
            )
            completion = aliases[0] if aliases else None
        if not completion:
            raise ValueError("TriviaQA row has no canonical answer or aliases")
        prompt = f"Question: {example['question']}\nAnswer:"
        return {"messages": [{"role": "user", "content": prompt},
                             {"role": "assistant", "content": str(completion)}]}

    prompt = example.get("prompt", example.get("instruction", example.get("question")))
    completion = example.get("completion", example.get("response", example.get("output", answer)))
    if prompt is None or completion is None:
        raise ValueError(f"Unsupported dataset row keys: {list(example)}")
    return {"messages": [{"role": "user", "content": str(prompt)},
                         {"role": "assistant", "content": str(completion)}]}
