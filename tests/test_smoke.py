import unittest
from src.main import find_duplicates, normalize

class DeduplicationTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("  HELLO   world "), "hello world")

    def test_similar_records_are_returned(self):
        result = find_duplicates(["reset my password", "reset my password", "sunny weather"], 0.99)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["left_index"], 0)

    def test_empty_input(self):
        self.assertTrue(find_duplicates(["", None]).empty)

if __name__ == "__main__":
    unittest.main()
