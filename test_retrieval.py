import json
from pathlib import Path
import subprocess
import sys
import unittest

from retrieval import Search, evaluate, load


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        self.engine = Search(load("docs.json"))

    def test_paraphrase_and_evidence(self):
        response = self.engine.answer("Can an erased document be restored?")
        self.assertEqual(response["citation"], "D04")
        expected = next(doc["text"] for doc in load("docs.json") if doc["id"] == "D04")
        self.assertEqual(response["answer"], expected)

    def test_abstain(self):
        self.assertEqual(self.engine.answer("Cafeteria lunch menu")["status"], "abstain")

    def test_metrics_and_rank(self):
        synthetic = [{"question": "Can an erased document be restored?", "expected": ["D04"]},
                     {"question": "Cafeteria lunch menu", "expected": []}]
        result = evaluate(self.engine, synthetic)
        self.assertEqual(result["hit_at_3"], 1.0)
        self.assertEqual(result["mrr_at_3"], 1.0)
        self.assertEqual(result["abstention_rate_on_unanswerable"], 1.0)

    def test_duplicate_and_malformed_corpus_records(self):
        docs = load("docs.json")
        for bad_docs, message in (
            (docs + [dict(docs[0])], "Duplicate document ID: D01"),
            ([{"id": " ", "title": "Title", "text": "Text"}], "non-empty id"),
            ([{"id": "D01", "title": "Title"}], "non-empty text"),
            ([{"id": " D01", "title": "Title", "text": "Text"}], "surrounding whitespace"),
            ([], "non-empty list"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    Search(bad_docs)

    def test_invalid_evaluation_labels_rejected(self):
        for case, message in (
            ({"question": "Test", "expected": ["D99"]}, "unknown document ID: D99"),
            ({"question": "Test", "expected": ["D01", "D01"]}, "duplicate expected IDs"),
            ({"question": "Test", "expected": "D01"}, "expected must be a list"),
            ({"question": "", "expected": []}, "non-empty question"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    evaluate(self.engine, [case])

    def test_cli_and_evaluation(self):
        script = Path(__file__).with_name("retrieval.py")
        result = subprocess.run([sys.executable, str(script), "eval", "--details"],
                                capture_output=True, check=True, text=True)
        metrics = json.loads(result.stdout)
        self.assertEqual(len(metrics["concept"]["cases"]), 12)
        for mode, score in (("lexical", 0.5), ("concept", 1.0)):
            self.assertEqual(metrics[mode]["hit_at_3"], score)
            self.assertEqual(metrics[mode]["mrr_at_3"], score)
            self.assertEqual(metrics[mode]["abstention_rate_on_unanswerable"], 1.0)
        response = subprocess.run([sys.executable, str(script), "ask", "erased document"],
                                  capture_output=True, check=True, text=True)
        self.assertEqual(json.loads(response.stdout)["citation"], "D04")
