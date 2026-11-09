import io
import json

import pytest
from conda_model_runtime import decision
from conda_model_runtime.exceptions import DecisionRequestError, DecisionResponseError


def test_build_request_from_every_flag_form():
    request = decision.build_request(
        {"ticket": 7},
        choices=["department=billing, technical ,shipping"],
        scores=["urgency=low,medium,high"],
        nouls=["refund=The customer wants a refund."],
        asks=["department=Which department should handle this?"],
    )

    assert request == {
        "state": {"ticket": 7},
        "questions": {
            "department": {
                "type": "choice",
                "instructions": "Which department should handle this?",
                "criteria": ["billing", "technical", "shipping"],
            },
            "urgency": {
                "type": "score",
                "instructions": "urgency",
                "criteria": ["low", "medium", "high"],
            },
            "refund": {"type": "noul", "instructions": "The customer wants a refund."},
        },
    }


def test_default_instructions_humanize_the_id():
    request = decision.build_request("s", choices=["needs_human-review=yes,no"])

    assert request["questions"]["needs_human-review"]["instructions"] == (
        "needs human review"
    )


def test_build_request_merges_the_questions_file(tmp_path):
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps({"sentiment": {"type": "noul", "instructions": "It is positive."}}),
        encoding="utf-8",
    )

    request = decision.build_request(
        "s", choices=["dept=a,b"], questions_file=str(path)
    )

    assert list(request["questions"]) == ["sentiment", "dept"]


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"choices": ["d=a,b"], "scores": ["d=lo,hi"]}, "defined twice"),
        ({"choices": ["sentiment=a,b"], "file": True}, "defined twice"),
        ({"choices": ["d"]}, "expected ID=option"),
        ({"choices": ["=a,b"]}, "expected ID=option"),
        ({"choices": ["my id=a,b"]}, "must not contain whitespace"),
        ({"choices": ["d=a,,b"]}, "every option needs a name"),
        ({"choices": ["d=a,a"]}, "appears twice"),
        ({"scores": ["u=only"]}, "at least 2 ordered levels"),
        ({"nouls": ["r=  "]}, "give the statement"),
        ({"asks": ["ghost=hi"]}, "no --choice or --score question"),
        ({"nouls": ["r=It is true."], "asks": ["r=more"]}, "already its instructions"),
        ({"file": True, "asks": ["sentiment=hi"]}, "set its instructions in the file"),
        ({"choices": ["d=a"], "asks": ["d=  "]}, "the instructions are empty"),
        ({}, "ask at least one question"),
    ],
)
def test_build_request_errors_are_readable(tmp_path, kwargs, message):
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps({"sentiment": {"type": "noul", "instructions": "It is positive."}}),
        encoding="utf-8",
    )
    questions_file = str(path) if kwargs.pop("file", False) else None

    with pytest.raises(DecisionRequestError, match=message):
        decision.build_request("s", questions_file=questions_file, **kwargs)


def test_choice_takes_at_most_255_options():
    labels = ",".join(f"o{i}" for i in range(256))

    with pytest.raises(DecisionRequestError, match="1-255 options, got 256"):
        decision.build_request("s", choices=[f"d={labels}"])


@pytest.mark.parametrize(
    "content,message",
    [("{", "not valid JSON"), ("[1, 2]", "must hold a JSON object")],
)
def test_questions_file_errors(tmp_path, content, message):
    path = tmp_path / "q.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(DecisionRequestError, match=message):
        decision.build_request("s", questions_file=str(path))


def test_missing_questions_file_is_a_request_error(tmp_path):
    with pytest.raises(DecisionRequestError, match="could not read the questions file"):
        decision.build_request("s", questions_file=str(tmp_path / "absent.json"))


def test_read_state_literal_file_stdin_and_json(tmp_path):
    path = tmp_path / "state.txt"
    path.write_text("from a file\n", encoding="utf-8")
    structured = tmp_path / "state.json"
    structured.write_text('{"subject": "refund"}\n', encoding="utf-8")

    assert decision.read_state("plain text") == "plain text"
    assert decision.read_state(f"@{path}") == "from a file"
    assert decision.read_state(f"@{structured}") == {"subject": "refund"}
    assert decision.read_state("-", stdin=io.StringIO('[{"role": "user"}]\n')) == [
        {"role": "user"}
    ]
    assert decision.read_state("[not json") == "[not json"
    assert decision.read_state('"quoted"') == '"quoted"'


@pytest.mark.parametrize("arg", ["", "   ", "-"])
def test_read_state_rejects_an_empty_state(arg):
    with pytest.raises(DecisionRequestError, match="the state is empty"):
        decision.read_state(arg, stdin=io.StringIO("\n"))


def test_read_state_reports_an_unreadable_file(tmp_path):
    with pytest.raises(DecisionRequestError, match="could not read the state file"):
        decision.read_state(f"@{tmp_path / 'absent.txt'}")


@pytest.mark.parametrize(
    "request_,message",
    [
        ([], "must be a JSON object"),
        ({"questions": {"q": {}}}, "non-empty 'state'"),
        ({"state": 3, "questions": {}}, "text, a JSON object, or a JSON array"),
        ({"state": "s", "questions": []}, "'questions' must be an object"),
        ({"state": "s", "questions": {"q": "x"}}, "definition must be an object"),
        ({"state": "s", "questions": {"q": {"type": "rank"}}}, "unknown type 'rank'"),
        (
            {"state": "s", "questions": {"q": {"type": "noul", "instructions": ""}}},
            "'instructions' must be non-empty",
        ),
        (
            {"state": "s", "questions": {"q": {"type": "choice", "instructions": "i"}}},
            "list of labels",
        ),
        (
            {
                "state": "s",
                "questions": {
                    "q": {"type": "choice", "instructions": "i", "criteria": []}
                },
            },
            "1-255 options, got 0",
        ),
        (
            {
                "state": "s",
                "questions": {
                    "q": {"type": "choice", "instructions": "i", "criteria": [1]}
                },
            },
            "non-empty string",
        ),
        (
            {
                "state": "s",
                "questions": {
                    "q": {"type": "score", "instructions": "i", "criteria": "lo"}
                },
            },
            "list of levels",
        ),
        (
            {
                "state": "s",
                "questions": {
                    "q": {"type": "score", "instructions": "i", "criteria": ["a", ""]}
                },
            },
            "every score level needs a description",
        ),
        (
            {
                "state": "s",
                "questions": {
                    "q": {"type": "noul", "instructions": "i", "criteria": {"yes": "y"}}
                },
            },
            "keyed only 'true'/'false'",
        ),
        (
            {
                "state": "s",
                "questions": {
                    "q": {"type": "noul", "instructions": "i", "criteria": ["true"]}
                },
            },
            "keyed only 'true'/'false'",
        ),
        (
            {
                "state": "s",
                "questions": {
                    "q": {
                        "type": "noul",
                        "instructions": "i",
                        "criteria": {"true": "T", "True": "t"},
                    }
                },
            },
            "criteria keys are case-insensitive, so 'true' and 'True' are the same key",
        ),
    ],
)
def test_validate_request_errors(request_, message):
    with pytest.raises(DecisionRequestError, match=message):
        decision.validate_request(request_)


def test_validate_request_accepts_structured_criteria():
    request = {
        "state": ["turn"],
        "questions": {
            "c": {
                "type": "choice",
                "instructions": "i",
                "criteria": {"a": "A", "b": "B"},
            },
            "n": {"type": "noul", "instructions": "i", "criteria": {"true": "T"}},
        },
    }

    assert decision.validate_request(request) is request


STATE = "Customer: I was charged twice for my order and nobody answers the phone."


def _response() -> dict:
    return {
        "model": "laya-rl-agent",
        "answers": {
            "department": {
                "type": "choice",
                "choice": "billing",
                "probabilities": {
                    "billing": 0.981,
                    "technical": 0.0045,
                    "shipping": 0.0146,
                },
                "confidence": 0.9047,
                "answer_confidence": 0.981,
            }
        },
        "usage": {"input_tokens": 85, "output_tokens": 0},
    }


def _full_request() -> dict:
    return decision.build_request(
        STATE,
        choices=["department=billing,technical,shipping"],
        scores=["urgency=low,medium,high"],
        nouls=["refund=The customer wants a refund."],
    )


def _full_response() -> dict:
    response = _response()
    response["answers"]["urgency"] = {
        "type": "score",
        "score": 0.5976,
        "legend": {"0": "low", "1": "medium", "2": "high"},
        "probabilities": {"0": 0.5997, "1": 0.2031, "2": 0.1972},
        "confidence": 0.1347,
        "answer_confidence": 0.5997,
    }
    response["answers"]["refund"] = {
        "type": "noul",
        "noul": 0.8125,
        "confidence": 0.8125,
    }
    return response


def test_validate_response_accepts_every_type():
    response = _full_response()

    assert decision.validate_response(_full_request(), response) is response


def _broken(edit) -> dict:
    response = _full_response()
    edit(response["answers"])
    return response


@pytest.mark.parametrize(
    "response,message",
    [
        ([], "no 'answers' object"),
        ({"answers": []}, "no 'answers' object"),
        (_broken(lambda a: a.pop("refund")), "did not answer question 'refund'"),
        (_broken(lambda a: a["refund"].update(type="choice")), "answered as 'choice'"),
        (_broken(lambda a: a["department"].update(confidence=1.5)), "no confidence in"),
        (_broken(lambda a: a["refund"].update(noul=None)), "no probability in"),
        (
            _broken(lambda a: a["department"].update(choice="sales")),
            "'sales' is not one of its options",
        ),
        (
            _broken(lambda a: a["department"]["probabilities"].pop("shipping")),
            "do not cover exactly its options",
        ),
        (
            _broken(lambda a: a["department"].update(probabilities=None)),
            "no per-option probabilities",
        ),
        (_broken(lambda a: a["urgency"].update(score=2.5)), "outside its 0-2 levels"),
        (
            _broken(lambda a: a["urgency"]["probabilities"].pop("2")),
            "do not cover exactly its levels",
        ),
    ],
)
def test_validate_response_errors(response, message):
    with pytest.raises(DecisionResponseError, match=message):
        decision.validate_response(_full_request(), response)


def test_format_response_is_a_table_in_question_order():
    table = decision.format_response(_full_response(), _full_request())

    lines = table.splitlines()
    assert lines[0].split() == ["QUESTION", "ANSWER", "CONFIDENCE", "PROBABILITIES"]
    assert lines[1].split() == [
        "department",
        "billing",
        "0.98",
        "billing=0.98",
        "shipping=0.01",
        "technical=0.00",
    ]
    assert lines[2].split() == [
        "urgency",
        "low",
        "(score",
        "0.60)",
        "0.60",
        "low=0.60",
        "medium=0.20",
        "high=0.20",
    ]
    assert lines[3].split() == ["refund", "true", "0.81", "true=0.81", "false=0.19"]
    assert table.endswith("\n")


def test_parse_cli_joins_words_and_reads_json_flag():
    request, as_json = decision.parse_cli(
        "cm decide m", ["charged", "twice", "--choice", "d=a,b", "--json"]
    )
    assert request["state"] == "charged twice"
    assert as_json is True


@pytest.mark.parametrize(
    "tokens,message",
    [
        (["--choice", "d=a,b"], "a decision needs a state"),
        (["state", "--bogus"], "unrecognized arguments"),
    ],
)
def test_parse_cli_usage_errors_are_request_errors(tokens, message):
    with pytest.raises(DecisionRequestError, match=message):
        decision.parse_cli("cm decide m", tokens)
