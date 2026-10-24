"""The ``decision`` task contract: one System One request in, one typed answer per question out.

A decision model reads a *state* (text, or a JSON object/array) and answers typed questions in one
forward pass. Nothing is generated: every answer is a calibrated probability over the options the
caller wrote. The request and response follow the ``/v1/systemone`` shape::

    request  = {"state": <str|object|array>,
                "questions": {<id>: {"type": "choice", "instructions": str, "criteria": [label, ...]},
                              <id>: {"type": "score",  "instructions": str, "criteria": [level, ...]},
                              <id>: {"type": "noul",   "instructions": str}}}
    response = {"answers": {<id>: {"type": "choice", "choice": label, "probabilities": {...},
                                   "confidence": float, ...}, ...}, ...}

This module is the ONLY place that shape is defined. ``cm decide`` and ``conda model decide`` build
and validate a request here, the engine (the ``conda-model-laya`` adapter, or llama.cpp's
``llama-server``) validates it again, and the runtime validates the engine's response before
printing it. It is contract only: stdlib, no engine code. The one engine-aware piece is
``limits_for``, the per-engine caps a request is checked against before an engine is started.

A choice question's ``criteria`` may be a list of labels or an object of label -> description. A
description may be any JSON value (text, an object, null); engines pass it to the model as given.
``systemone_body`` turns the list form into the object form that llama-server requires, and
lowercases noul ``criteria`` keys, since llama-server reads only ``"true"`` and ``"false"``. Those
keys are case-insensitive, so validation refuses two that differ only in case, for every engine.
Responses may carry extra fields (``model``, ``usage``, ``routing``); they are kept as they are. A
noul answer may omit ``confidence`` (llama-server does): the table then shows ``|2p - 1|``.

CLI input (shared by both front ends through ``add_arguments``)::

    --choice ID=a,b,c       a choice question over the comma-separated labels (repeatable)
    --score  ID=low,mid,hi  a score question over ordered levels, lowest first (repeatable)
    --noul   ID="statement" a yes/no question: is the statement true of the state? (repeatable)
    --ask    ID="text"      instructions for a --choice/--score question (default: the ID)
    --questions FILE        a JSON file holding a full systemone ``questions`` object
    --json                  print the raw response instead of the table

The state is positional: literal text, ``@path`` to read a file, or ``-`` for stdin. Text that
parses as a JSON object or array is sent as that structure.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import TYPE_CHECKING, NamedTuple, NoReturn

from .exceptions import DecisionRequestError, DecisionResponseError

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from typing import TextIO

TASK = "decision"
INTERFACE = "systemone/v1"
QUESTION_TYPES = ("choice", "score", "noul")
# One choice question's option count. Laya's head scores each option as its own token span; 255
# keeps a request well inside every checkpoint's head budget.
MAX_CHOICE_CRITERIA = 255
# A score is an expected index over ordered levels, which needs at least two levels to mean anything.
MIN_SCORE_LEVELS = 2
_NOUL_KEYS = frozenset({"true", "false"})


class DecisionLimits(NamedTuple):
    """The caps an engine puts on one question, checked before the engine is started."""

    max_choice_options: int
    max_score_levels: int | None  # None: no cap beyond MIN_SCORE_LEVELS


# llama-server (tools/server/server-decision.cpp, llama.cpp 0.6.0) takes 2-10 score levels and at
# most 255 choice options; some model types allow fewer options, which the server reports as a 400.
_ENGINE_LIMITS = {
    "laya-engine": DecisionLimits(MAX_CHOICE_CRITERIA, None),
    "llamacpp-engine": DecisionLimits(MAX_CHOICE_CRITERIA, 10),
}


def limits_for(engine: str) -> DecisionLimits:
    """The per-question caps of a decision engine (the contract's own caps for an unknown one)."""
    return _ENGINE_LIMITS.get(engine, DecisionLimits(MAX_CHOICE_CRITERIA, None))


def check_limits(request: dict, engine: str) -> None:
    """Raise ``DecisionRequestError`` if a validated request exceeds ``engine``'s caps."""
    limits = limits_for(engine)
    for qid, question in request["questions"].items():
        criteria = question.get("criteria")
        if question["type"] == "choice" and len(criteria) > limits.max_choice_options:
            raise DecisionRequestError(
                f"question {qid!r}: {engine} takes at most {limits.max_choice_options} options "
                f"per choice question, got {len(criteria)}"
            )
        if (
            question["type"] == "score"
            and limits.max_score_levels is not None
            and len(criteria) > limits.max_score_levels
        ):
            raise DecisionRequestError(
                f"question {qid!r}: {engine} takes at most {limits.max_score_levels} score "
                f"levels, got {len(criteria)}"
            )


def systemone_body(request: dict) -> dict:
    """The validated request as llama-server's ``/v1/systemone`` takes it.

    List-shaped choice criteria become an object of ``label -> null``, and noul criteria keys are
    lowercased (llama-server reads only ``"true"`` and ``"false"``). Lowercasing cannot merge two
    keys: ``validate_request`` already refused criteria whose keys differ only in case. The caller
    keeps ``request`` itself, unchanged, for validating the answer.
    """
    questions = {}
    for qid, question in request["questions"].items():
        criteria = question.get("criteria")
        if question["type"] == "choice" and isinstance(criteria, list):
            question = {**question, "criteria": dict.fromkeys(criteria)}
        elif question["type"] == "noul" and isinstance(criteria, dict):
            question = {
                **question,
                "criteria": {key.lower(): value for key, value in criteria.items()},
            }
        questions[qid] = question
    return {**request, "questions": questions}


# --- state ------------------------------------------------------------------------------------


def read_state(arg: str, stdin: TextIO | None = None) -> str | dict | list:
    """Resolve the positional state: literal text, ``@path``, or ``-`` (stdin).

    Text that parses as a JSON object or array becomes that structure; anything else stays text.
    """
    if arg == "-":
        stream = sys.stdin if stdin is None else stdin
        text = stream.read().rstrip("\r\n")
        source = "stdin"
    elif arg.startswith("@") and len(arg) > 1:
        path = arg[1:]
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read().rstrip("\r\n")
        except (OSError, UnicodeDecodeError) as exc:
            raise DecisionRequestError(
                f"could not read the state file {path}: {exc}"
            ) from exc
        source = path
    else:
        text = arg
        source = "the state argument"
    if not text.strip():
        raise DecisionRequestError(f"the state is empty (read from {source})")
    stripped = text.strip()
    if stripped[:1] in ("{", "["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return text  # looks like JSON but is not: it is just text that starts with a bracket
        if isinstance(parsed, (dict, list)):
            return parsed
    return text


# --- request ----------------------------------------------------------------------------------


def _split_flag(flag: str, token: str, shape: str) -> tuple[str, str]:
    qid, sep, value = token.partition("=")
    qid = qid.strip()
    if not sep or not qid:
        raise DecisionRequestError(f"{flag} {token!r}: expected {shape}")
    if any(char.isspace() for char in qid):
        raise DecisionRequestError(
            f"{flag} {token!r}: the question ID {qid!r} must not contain whitespace"
        )
    return qid, value


def _labels(flag: str, qid: str, value: str) -> list[str]:
    labels = [label.strip() for label in value.split(",")]
    if any(not label for label in labels):
        raise DecisionRequestError(
            f"{flag} {qid}: every option needs a name (got {value!r}; separate options with commas)"
        )
    return labels


def _default_instructions(qid: str) -> str:
    return qid.replace("_", " ").replace("-", " ")


def _load_questions_file(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            questions = json.load(fh)
    except (OSError, UnicodeDecodeError) as exc:
        raise DecisionRequestError(
            f"could not read the questions file {path}: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise DecisionRequestError(
            f"the questions file {path} is not valid JSON: {exc.msg} (line {exc.lineno})"
        ) from exc
    if not isinstance(questions, dict):
        raise DecisionRequestError(
            f"the questions file {path} must hold a JSON object of question ID -> definition"
        )
    return questions


def build_request(
    state: str | dict | list,
    choices: Iterable[str] = (),
    scores: Iterable[str] = (),
    nouls: Iterable[str] = (),
    asks: Iterable[str] = (),
    questions_file: str | None = None,
) -> dict:
    """Assemble ``{"state": ..., "questions": {...}}`` from the CLI flags and ``--questions``.

    A question ID may be defined once, by a flag or by the file. ``--ask`` sets the instructions of
    a ``--choice``/``--score`` question; a noul's statement is already its instructions.
    """
    questions: dict[str, dict] = {}
    origin: dict[str, str] = {}

    def define(qid: str, flag: str, question: dict) -> None:
        if qid in questions:
            raise DecisionRequestError(
                f"question ID {qid!r} is defined twice ({origin[qid]} and {flag}); "
                "give each question its own ID"
            )
        questions[qid] = question
        origin[qid] = flag

    if questions_file is not None:
        for qid, question in _load_questions_file(questions_file).items():
            define(qid, "--questions", question)
    for token in choices:
        qid, value = _split_flag("--choice", token, "ID=option,option,...")
        define(
            qid,
            "--choice",
            {
                "type": "choice",
                "instructions": _default_instructions(qid),
                "criteria": _labels("--choice", qid, value),
            },
        )
    for token in scores:
        qid, value = _split_flag("--score", token, "ID=lowest,...,highest")
        define(
            qid,
            "--score",
            {
                "type": "score",
                "instructions": _default_instructions(qid),
                "criteria": _labels("--score", qid, value),
            },
        )
    for token in nouls:
        qid, value = _split_flag("--noul", token, 'ID="statement"')
        if not value.strip():
            raise DecisionRequestError(
                f"--noul {qid}: give the statement to judge true or false"
            )
        define(qid, "--noul", {"type": "noul", "instructions": value.strip()})
    for token in asks:
        qid, value = _split_flag("--ask", token, 'ID="instructions"')
        if qid not in questions:
            raise DecisionRequestError(
                f"--ask {qid}: no --choice or --score question has that ID"
            )
        if origin[qid] == "--questions":
            raise DecisionRequestError(
                f"--ask {qid}: that question comes from --questions; set its instructions in the file"
            )
        if origin[qid] == "--noul":
            raise DecisionRequestError(
                f"--ask {qid}: a --noul statement is already its instructions"
            )
        if not value.strip():
            raise DecisionRequestError(f"--ask {qid}: the instructions are empty")
        questions[qid]["instructions"] = value.strip()
    request = {"state": state, "questions": questions}
    validate_request(request)
    return request


def _check_instructions(qid: str, question: dict) -> None:
    instructions = question.get("instructions")
    if isinstance(instructions, str):
        if instructions.strip():
            return
    elif isinstance(instructions, (dict, list)) and instructions:
        return
    raise DecisionRequestError(
        f"question {qid!r}: 'instructions' must be non-empty text (what should the model decide?)"
    )


def _check_choice(qid: str, criteria: object) -> None:
    if isinstance(criteria, dict):
        labels = list(criteria)
    elif isinstance(criteria, list):
        labels = criteria
    else:
        raise DecisionRequestError(
            f"question {qid!r}: a choice question takes 'criteria' as a list of labels "
            "or an object of label -> description"
        )
    if not 1 <= len(labels) <= MAX_CHOICE_CRITERIA:
        raise DecisionRequestError(
            f"question {qid!r}: a choice question takes 1-{MAX_CHOICE_CRITERIA} options, "
            f"got {len(labels)}"
        )
    seen: set[str] = set()
    for label in labels:
        if not isinstance(label, str) or not label.strip():
            raise DecisionRequestError(
                f"question {qid!r}: every choice option must be a non-empty string, got {label!r}"
            )
        if label in seen:
            raise DecisionRequestError(
                f"question {qid!r}: the option {label!r} appears twice"
            )
        seen.add(label)


def _check_score(qid: str, criteria: object) -> None:
    if not isinstance(criteria, list):
        raise DecisionRequestError(
            f"question {qid!r}: a score question takes 'criteria' as a list of levels, lowest first"
        )
    if len(criteria) < MIN_SCORE_LEVELS:
        raise DecisionRequestError(
            f"question {qid!r}: a score question needs at least {MIN_SCORE_LEVELS} ordered "
            f"levels, got {len(criteria)}"
        )
    if any(level is None or level == "" for level in criteria):
        raise DecisionRequestError(
            f"question {qid!r}: every score level needs a description"
        )


def _check_noul(qid: str, criteria: object) -> None:
    """Noul criteria are optional; when given, an object keyed ``true``/``false`` in any case.

    Keys are case-insensitive (Laya folds them, and ``systemone_body`` lowercases them for
    llama-server), so two keys that differ only in case would name the same answer twice and one
    description would be lost. Both engines refuse such a request here, before anything is sent."""
    if criteria is None:
        return
    keys = (
        {str(key).lower() for key in criteria} if isinstance(criteria, dict) else None
    )
    if keys is None or not keys <= _NOUL_KEYS:
        raise DecisionRequestError(
            f"question {qid!r}: a noul question's optional 'criteria' is an object keyed "
            "only 'true'/'false'"
        )
    if len(keys) < len(criteria):  # cheap check; name the collisions only on failure
        _refuse_case_collisions(qid, criteria)


def _refuse_case_collisions(qid: str, keys: Iterable[object]) -> NoReturn:
    """Raise ``DecisionRequestError`` naming the keys that are the same key ignoring case."""
    groups: dict[str, list[str]] = {}
    for key in keys:
        groups.setdefault(str(key).lower(), []).append(repr(key))
    same = "; ".join(" and ".join(g) for g in groups.values() if len(g) > 1)
    raise DecisionRequestError(
        f"question {qid!r}: criteria keys are case-insensitive, so {same} are the same key; "
        "give each key once"
    )


def validate_request(request: object) -> dict:
    """Check a systemone request per question type; return it, or raise ``DecisionRequestError``."""
    if not isinstance(request, dict):
        raise DecisionRequestError("a decision request must be a JSON object")
    state = request.get("state")
    if state is None or (isinstance(state, str) and not state.strip()):
        raise DecisionRequestError("a decision request needs a non-empty 'state'")
    if not isinstance(state, (str, dict, list)):
        raise DecisionRequestError(
            "'state' must be text, a JSON object, or a JSON array"
        )
    questions = request.get("questions")
    if not isinstance(questions, dict):
        raise DecisionRequestError(
            "'questions' must be an object of question ID -> definition"
        )
    if not questions:
        raise DecisionRequestError(
            "ask at least one question (--choice, --score, --noul, or --questions FILE)"
        )
    for qid, question in questions.items():
        if not isinstance(qid, str) or not qid.strip():
            raise DecisionRequestError(
                f"question IDs must be non-empty strings, got {qid!r}"
            )
        if not isinstance(question, dict):
            raise DecisionRequestError(
                f"question {qid!r}: definition must be an object"
            )
        qtype = question.get("type")
        if qtype not in QUESTION_TYPES:
            raise DecisionRequestError(
                f"question {qid!r}: unknown type {qtype!r}; use one of {', '.join(QUESTION_TYPES)}"
            )
        _check_instructions(qid, question)
        criteria = question.get("criteria")
        if qtype == "choice":
            _check_choice(qid, criteria)
        elif qtype == "score":
            _check_score(qid, criteria)
        else:
            _check_noul(qid, criteria)
    return request


# --- response ---------------------------------------------------------------------------------


def _probability(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def _choice_labels(question: dict) -> list[str]:
    criteria = question["criteria"]
    return list(criteria) if isinstance(criteria, dict) else list(criteria)


def validate_response(request: dict, response: object) -> dict:
    """Check that ``response`` answers every question of ``request`` with its type's fields."""
    if not isinstance(response, dict) or not isinstance(response.get("answers"), dict):
        raise DecisionResponseError("the engine's response has no 'answers' object")
    answers = response["answers"]
    for qid, question in request["questions"].items():
        answer = answers.get(qid)
        qtype = question["type"]
        if not isinstance(answer, dict):
            raise DecisionResponseError(f"the engine did not answer question {qid!r}")
        if answer.get("type", qtype) != qtype:
            raise DecisionResponseError(
                f"question {qid!r} is a {qtype} question but was answered as {answer.get('type')!r}"
            )
        if qtype == "noul":
            if not _probability(answer.get("noul")):
                raise DecisionResponseError(
                    f"question {qid!r}: the noul answer has no probability in [0, 1]"
                )
            # llama-server answers a noul with its probability only.
            if "confidence" in answer and not _probability(answer["confidence"]):
                raise DecisionResponseError(
                    f"question {qid!r}: the answer's confidence is not in [0, 1]"
                )
            continue
        if not _probability(answer.get("confidence")):
            raise DecisionResponseError(
                f"question {qid!r}: the answer has no confidence in [0, 1]"
            )
        probabilities = answer.get("probabilities")
        if not isinstance(probabilities, dict) or not all(
            _probability(p) for p in probabilities.values()
        ):
            raise DecisionResponseError(
                f"question {qid!r}: the answer has no per-option probabilities"
            )
        if qtype == "choice":
            labels = _choice_labels(question)
            if answer.get("choice") not in labels:
                raise DecisionResponseError(
                    f"question {qid!r}: the answer {answer.get('choice')!r} is not one of its options"
                )
            if set(probabilities) != set(labels):
                raise DecisionResponseError(
                    f"question {qid!r}: the probabilities do not cover exactly its options"
                )
        else:
            score = answer.get("score")
            levels = len(question["criteria"])
            if (
                not isinstance(score, (int, float))
                or isinstance(score, bool)
                or not 0 <= score <= levels - 1
            ):
                raise DecisionResponseError(
                    f"question {qid!r}: the score {score!r} is outside its 0-{levels - 1} levels"
                )
            if len(probabilities) != levels:
                raise DecisionResponseError(
                    f"question {qid!r}: the probabilities do not cover exactly its levels"
                )
    return response


def _confidence(answer: dict) -> float:
    calibrated = answer.get("answer_confidence")
    if _probability(calibrated):
        return calibrated
    if "confidence" in answer:
        return answer["confidence"]
    # A noul answer without a confidence: its distance from a coin flip.
    return abs(2 * answer["noul"] - 1)


def _answer_cells(qid: str, question: dict | None, answer: dict) -> tuple[str, str]:
    qtype = answer.get("type") or (question or {}).get("type")
    if qtype == "noul":
        p_true = answer["noul"]
        verdict = "true" if p_true >= 0.5 else "false"
        return verdict, f"true={p_true:.2f} false={1 - p_true:.2f}"
    probabilities = answer["probabilities"]
    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    if qtype == "score":
        # The most probable level, with the expected score (a probability-weighted level index).
        # Rounding the expected score instead would name a level the model did not favour.
        legend = answer.get("legend") or {}
        likeliest = ranked[0][0]
        text = f"{legend.get(likeliest, likeliest)} (score {answer['score']:.2f})"
        cells = " ".join(
            f"{legend.get(key, key)}={p:.2f}"
            for key, p in sorted(probabilities.items(), key=lambda item: int(item[0]))
        )
        return text, cells
    return str(answer["choice"]), " ".join(f"{label}={p:.2f}" for label, p in ranked)


def format_response(response: dict, request: dict | None = None) -> str:
    """A human-readable table: per question, the answer, its confidence, and every probability."""
    questions = (request or {}).get("questions", {})
    order = list(questions) or list(response["answers"])
    rows = [("QUESTION", "ANSWER", "CONFIDENCE", "PROBABILITIES")]
    for qid in order:
        answer = response["answers"][qid]
        text, probabilities = _answer_cells(qid, questions.get(qid), answer)
        rows.append((qid, text, f"{_confidence(answer):.2f}", probabilities))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]) - 1)]
    lines = [
        "  ".join(
            [*(cell.ljust(widths[i]) for i, cell in enumerate(row[:-1])), row[-1]]
        ).rstrip()
        for row in rows
    ]
    return "\n".join(lines) + "\n"


# --- argument parsing (shared by `cm` and the conda plugin) ---------------------------------------


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the question and output flags to a front end's parser."""
    parser.add_argument(
        "--choice",
        action="append",
        default=[],
        metavar="ID=a,b,c",
        help="ask which of the comma-separated options applies (repeatable)",
    )
    parser.add_argument(
        "--score",
        action="append",
        default=[],
        metavar="ID=low,mid,high",
        help="ask where the state falls on ordered levels, lowest first (repeatable)",
    )
    parser.add_argument(
        "--noul",
        action="append",
        default=[],
        metavar='ID="statement"',
        help="ask whether the statement is true of the state (repeatable)",
    )
    parser.add_argument(
        "--ask",
        action="append",
        default=[],
        metavar='ID="instructions"',
        help="instructions for a --choice/--score question (default: its ID)",
    )
    parser.add_argument(
        "--questions",
        dest="questions_file",
        default=None,
        metavar="FILE",
        help="JSON file holding a full systemone `questions` object",
    )
    parser.add_argument(
        "--json",
        dest="decision_json",
        action="store_true",
        help="print the raw systemone response instead of the table",
    )


def request_from_args(args: argparse.Namespace, state_arg: str | None) -> dict:
    """Build and validate a request from parsed ``add_arguments`` flags plus the state argument."""
    if not state_arg:
        raise DecisionRequestError(
            'a decision needs a state: text, @file, or - for stdin (e.g. "Customer: I was charged twice")'
        )
    return build_request(
        read_state(state_arg),
        choices=args.choice,
        scores=args.score,
        nouls=args.noul,
        asks=args.ask,
        questions_file=args.questions_file,
    )


class ArgumentParser(argparse.ArgumentParser):
    """An argparse parser that raises ``DecisionRequestError`` instead of exiting on a usage error."""

    def error(self, message: str) -> NoReturn:
        raise DecisionRequestError(message)


def parse_cli(prog: str, tokens: Sequence[str]) -> tuple[dict, bool]:
    """Parse ``<state> [flags]`` for a front end without argparse of its own (``cm``).

    Returns ``(request, as_json)``.
    """
    parser = ArgumentParser(prog=prog, add_help=False)
    # Unquoted words are joined into one state, the way `cm run` joins prompt words.
    parser.add_argument("state", nargs="*")
    add_arguments(parser)
    args = parser.parse_args(list(tokens))
    return request_from_args(args, " ".join(args.state)), args.decision_json
