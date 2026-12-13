from __future__ import annotations

import csv
import json
from pathlib import Path
import pytest

from kalibrag import evaluate, to_eval_examples, load_dataset, EvalExample


def test_universal_aliases_coercion():
    # Case 1: query, contexts, prediction, is_faithful
    raw = {
        "query": "Where is the Eiffel Tower?",
        "contexts": ["The Eiffel Tower is located in Paris, France."],
        "prediction": "It is in Paris.",
        "gold_reference": "Paris",
        "is_faithful": True,
        "difficulty": "easy",
    }
    ex = EvalExample(**raw)
    assert ex.input == "Where is the Eiffel Tower?"
    assert ex.context == ["The Eiffel Tower is located in Paris, France."]
    assert ex.reference == "Paris"
    assert ex.metadata["precomputed_output"] == "It is in Paris."
    assert ex.metadata["ground_truth_label"] == 1
    assert ex.metadata["difficulty"] == "easy"


def test_single_string_context_coercion():
    raw = {
        "question": "What is water?",
        "context": "Water is a chemical compound consisting of two hydrogen atoms and one oxygen atom.",
        "actual_output": "H2O",
    }
    ex = EvalExample.model_validate(raw)
    assert isinstance(ex.context, list)
    assert len(ex.context) == 1
    assert "chemical compound" in ex.context[0]
    assert ex.metadata["precomputed_output"] == "H2O"


def test_dict_chunk_context_coercion():
    raw = {
        "prompt": "Who wrote Hamlet?",
        "retrieved_contexts": [
            {"page_content": "Hamlet is a tragedy written by William Shakespeare.", "metadata": {"source": "doc1"}},
            {"text": "Shakespeare wrote many plays in London.", "score": 0.95},
        ],
        "answer": "Shakespeare",
    }
    ex = EvalExample(**raw)
    assert ex.context is not None
    assert len(ex.context) == 2
    assert "William Shakespeare" in ex.context[0]
    assert "London" in ex.context[1]
    assert ex.metadata["precomputed_output"] == "Shakespeare"


def test_to_eval_examples_from_list_of_dicts():
    data = [
        {"question": "Q1", "context": ["C1"], "answer": "A1"},
        {"user_input": "Q2", "documents": ["C2"], "response": "A2"},
    ]
    examples = to_eval_examples(data)
    assert len(examples) == 2
    assert examples[0].input == "Q1"
    assert examples[0].context == ["C1"]
    assert examples[0].metadata["precomputed_output"] == "A1"
    assert examples[1].input == "Q2"
    assert examples[1].context == ["C2"]
    assert examples[1].metadata["precomputed_output"] == "A2"


def test_to_eval_examples_from_dict_of_lists():
    col_data = {
        "question": ["What is 1+1?", "What is 2+2?"],
        "context": [["1+1 is 2"], ["2+2 is 4"]],
        "output": ["2", "4"],
    }
    examples = to_eval_examples(col_data)
    assert len(examples) == 2
    assert examples[0].input == "What is 1+1?"
    assert examples[1].input == "What is 2+2?"


def test_load_dataset_from_json_and_csv(tmp_path: Path):
    # Test JSON array
    json_path = tmp_path / "test_data.json"
    json_path.write_text(json.dumps([
        {"query": "JSON Q1", "context": ["JSON C1"], "prediction": "JSON A1"},
        {"query": "JSON Q2", "context": ["JSON C2"], "prediction": "JSON A2"},
    ]), encoding="utf-8")
    json_ex = load_dataset(str(json_path))
    assert len(json_ex) == 2
    assert json_ex[0].input == "JSON Q1"

    # Test CSV
    csv_path = tmp_path / "test_data.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "context", "answer"])
        writer.writeheader()
        writer.writerow({"question": "CSV Q1", "context": "CSV C1", "answer": "CSV A1"})
        writer.writerow({"question": "CSV Q2", "context": "CSV C2", "answer": "CSV A2"})

    csv_ex = load_dataset(str(csv_path))
    assert len(csv_ex) == 2
    assert csv_ex[0].input == "CSV Q1"
    assert csv_ex[0].context == ["CSV C1"]
    assert csv_ex[0].metadata["precomputed_output"] == "CSV A1"


def test_evaluate_dynamic_dataset():
    data = [
        {
            "question": "What is the capital of France?",
            "context": "Paris is the capital of France.",
            "answer": "Paris.",
        }
    ]
    # Uses dummy backend for instant unit testing
    res = evaluate(
        data=data,
        track="rag",
        metrics=["faithfulness"],
        judge_backend="dummy",
        judge_config={"default_score": 1.0},
        no_cache=True,
    )
    assert "faithfulness" in res.scores
    assert 0.0 <= res.scores["faithfulness"] <= 1.0
    assert len(res.per_example) == 1
    assert res.per_example[0]["output"] == "Paris."
    assert "KALIBRAG EVALUATION SUMMARY" in res.summary()


