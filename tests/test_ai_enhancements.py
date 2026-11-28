import unittest
from unittest.mock import patch

from app import reranker_service


class _FakeCrossEncoder:
    def predict(self, pairs):
        # Score higher if "target" appears in the chunk text
        return [0.95 if "target" in text else 0.1 for _, text in pairs]


class TestRerankerService(unittest.TestCase):
    def test_rerank_sorts_by_cross_encoder_score(self):
        candidates = [
            {"text": "unrelated chunk", "source": "a.pdf", "page": 1, "score": 0.8},
            {"text": "contains target fact", "source": "a.pdf", "page": 2, "score": 0.5},
            {"text": "another chunk", "source": "a.pdf", "page": 3, "score": 0.7},
        ]
        with patch.object(reranker_service, "_get_cross_encoder", return_value=_FakeCrossEncoder()):
            results = reranker_service.rerank("find target", candidates, top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["text"], "contains target fact")
        self.assertEqual(results[0]["rerank_score"], 0.95)

    def test_rerank_falls_back_when_model_unavailable(self):
        candidates = [
            {"text": "first", "source": "a.pdf", "page": 1, "score": 0.8},
            {"text": "second", "source": "a.pdf", "page": 2, "score": 0.5},
        ]
        with patch.object(reranker_service, "_get_cross_encoder", return_value=None):
            results = reranker_service.rerank("query", candidates, top_k=1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["text"], "first")
        self.assertNotIn("rerank_score", results[0])


if __name__ == "__main__":
    unittest.main()
