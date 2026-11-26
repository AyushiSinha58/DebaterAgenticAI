import re
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, ValidationError, create_model

# ---------- schema (built with create_model, so no classes) ----------
CRITERIA = ("responsiveness", "support", "consistency")


def norm_winner(v):
    # Accept "a", "Debater B", "Tie", "draw"; anything else falls through and fails validation.
    if isinstance(v, str):
        s = v.strip().strip(".\"'")
        if s.lower() in ("tie", "draw"):
            return "tie"
        m = re.fullmatch(r"(?:debater\s*)?([ab])", s, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return v


Score = Annotated[int, Field(ge=1, le=5)]
Winner = Annotated[Literal["A", "B", "tie"], BeforeValidator(norm_winner)]

Scores = create_model("Scores", **{name: (Score, ...) for name in CRITERIA})
Verdict = create_model(
    "Verdict",
    notes=(str, ""),
    A=(Scores, ...),
    B=(Scores, ...),
    winner=(Winner, ...),
    reason=(str, ""),
)


# ---------- parsing ----------
def extract_json(raw):
    # The judge may wrap its JSON in a code fence or prose; take the outermost braces.
    try:
        return raw[raw.index("{"): raw.rindex("}") + 1]
    except ValueError:
        return None


def describe_errors(e):
    # "A.support: Input should be less than or equal to 5; winner: Input should be 'A', 'B' or 'tie'"
    return "; ".join(
        ".".join(str(p) for p in err["loc"]) + (": " if err["loc"] else "") + err["msg"]
        for err in e.errors()
    )


def parse_judge(raw):
    # Returns (data, error). Exactly one of them is empty.
    js = extract_json(raw or "")
    if js is None:
        return None, "no JSON object found in the reply"
    try:
        return Verdict.model_validate_json(js).model_dump(), ""
    except ValidationError as e:
        return None, describe_errors(e)