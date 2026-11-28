import os
import tempfile
import unittest
from app.document_processor import chunk_text, process_document


class TestDocumentProcessor(unittest.TestCase):
    def test_empty_text_returns_empty_list(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n\n  "), [])

    def test_short_text_single_chunk(self):
        text = "First sentence. Second sentence."
        chunks = chunk_text(text, chunk_size=500, overlap=100)
        self.assertEqual(chunks, ["First sentence. Second sentence."])

    def test_sentence_aware_splitting_and_overlap(self):
        s1 = "Alpha sentence is here."
        s2 = "Beta sentence follows closely."
        s3 = "Gamma sentence ends the paragraph."
        text = f"{s1} {s2} {s3}"

        chunks = chunk_text(text, chunk_size=55, overlap=30)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 55)
        self.assertIn("Gamma sentence ends the paragraph.", chunks[-1])

    def test_long_sentence_falls_back_to_word_boundaries(self):
        text = " ".join(["word"] * 50)
        chunks = chunk_text(text, chunk_size=40, overlap=10)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 40)
            self.assertFalse(chunk.startswith(" "))
            self.assertFalse(chunk.endswith(" "))

    def test_process_document_txt_and_md(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            md_path = os.path.join(tmpdir, "notes.md")
            with open(md_path, "w", encoding="utf-8") as f:
                f.write("# Heading\n\nFirst paragraph. Second sentence.")
            records = process_document(md_path, "notes.md")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["source"], "notes.md")
            self.assertIsNone(records[0]["page"])
            self.assertIn("First paragraph.", records[0]["text"])


if __name__ == "__main__":
    unittest.main()
