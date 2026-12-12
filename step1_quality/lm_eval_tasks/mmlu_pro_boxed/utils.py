"""Prompt and scoring of mmlu_pro_boxed: MMLU-Pro (TIGER-Lab/MMLU-Pro, test split, 12 032 questions with three to ten
options, lettered A to J), zero-shot, the model reasoning then boxing the letter of its answer, as reasoning models are
usually evaluated.
Order: the test split is sorted by subject; process_docs shuffles it once with a fixed seed (0), so that the first
questions (the dry run's) mix the subjects. Every run uses the same order, so (doc_id, doc_hash) pair the versions.
Prompt: the question, the options one per line ("A. ..."), then the instruction to box the letter.
Scoring: the content of the last \\boxed{...} (braces balanced, "\\boxed {" accepted) is unwrapped from LaTeX text
commands (\\text, \\textrm, \\textsf, \\textbf, \\textit, \\mathrm, \\mathsf, \\mathbf, \\mathit, \\mbox,
\\operatorname), from LaTeX spacing (\\, \\; \\: \\! \\quad), dollar signs and surrounding braces, and from a leading
"answer", "option" or "choice" (with "the", "final", "correct", "is", ":" around them). It must then be one option
letter in parentheses, followed by anything ("(C) 42 m/s"), or one option letter followed by nothing or by a period,
colon, comma or closing parenthesis ("C", "C.", "C) 42 m/s", "C, 42 m/s"); a lowercase letter counts only when it is
the whole content ("c", "(c)"). A letter followed by a bare space and words ("I think C", "C and D") is not read: the
first word could be the letter I. It is right if it is the reference letter (the dataset's "answer"). An answer
without \\boxed{} counts wrong (the instruction asked for it); boxed_found reports how often there was a box, and
letter_found how often a letter was read in it.
"""
import re

LETTERS = "ABCDEFGHIJ"
BOXED = re.compile(r"\\boxed\s*\{")
WRAPPER = re.compile(r"\\(?:text|textrm|textsf|textbf|textit|mathrm|mathsf|mathbf|mathit|mbox|operatorname)\s*"
                     r"\{([^{}]*)\}")
SPACING = re.compile(r"\\(?:[,;:! ]|q?quad\b)")
PREFIX = re.compile(r"^(?:the\s+)?(?:final\s+)?(?:correct\s+)?(?:answer|option|choice)(?:\s+is)?\s*[:=]?\s*",
                    re.IGNORECASE)
PAREN = re.compile(r"^\(([A-J])\)")
PLAIN = re.compile(r"^([A-J])(?:\s*[.:),]|$)")
LOWER_ALONE = re.compile(r"^\(?([a-j])\)?\.?$")


def process_docs(dataset):
    return dataset.shuffle(seed=0)


def doc_to_text(doc):
    lines = [doc["question"].strip(), ""]
    for letter, option in zip(LETTERS, doc["options"]):
        lines.append("%s. %s" % (letter, str(option).strip()))
    lines += ["", "Please reason step by step, and put the letter of your final answer within \\boxed{}."]
    return "\n".join(lines)


def last_boxed(text):
    """Content of the last \\boxed{...} (nested braces allowed), or None (same rule as gsm8k_boxed)."""
    starts = list(BOXED.finditer(text))
    if not starts:
        return None
    i, depth = starts[-1].end(), 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def to_letter(content):
    """The option letter a boxed content stands for, or None."""
    s = content
    for _ in range(3):  # nested wrappers, such as \textbf{\text{C}}
        s = WRAPPER.sub(lambda m: m.group(1), s)
    s = SPACING.sub(" ", s).replace("\\$", "").replace("$", "")
    s = s.strip().strip("{}").strip()
    s = PREFIX.sub("", s).strip()
    for pattern in (PAREN, PLAIN):
        m = pattern.match(s)
        if m:
            return m.group(1)
    m = LOWER_ALONE.match(s)
    return m.group(1).upper() if m else None


def process_results(doc, results):
    content = last_boxed(results[0])
    letter = to_letter(content) if content is not None else None
    right = letter is not None and letter == doc["answer"].strip()
    return {"exact_match": 1.0 if right else 0.0, "boxed_found": 1.0 if content is not None else 0.0,
            "letter_found": 1.0 if letter is not None else 0.0}
