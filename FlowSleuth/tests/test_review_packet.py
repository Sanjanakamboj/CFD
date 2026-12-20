import json
from pathlib import Path
import tempfile
import unittest

from flowsleuth.review_packet import build_review_packet


BENCHMARK = Path("evaluation/benchmark")


class ReviewPacketTests(unittest.TestCase):
    def test_packet_neutralizes_case_names_and_separates_key(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            key = root / "participant-key.json"
            result = build_review_packet(BENCHMARK, packet, key)
            self.assertEqual(result["case_count"], 12)
            self.assertTrue(key.is_file())
            self.assertFalse((packet / "participant-key.json").exists())
            case_names = sorted(path.name for path in (packet / "cases").iterdir())
            self.assertEqual(len(case_names), 12)
            self.assertTrue(all(name.startswith("review-") for name in case_names))
            packet_text = "\n".join(
                path.read_text(encoding="utf-8")
                for path in packet.rglob("*")
                if path.is_file()
            )
            self.assertNotIn("case-12-cascade", packet_text)
            mapping = json.loads(key.read_text(encoding="utf-8"))["mapping"]
            expected_case_ids = {
                path.parent.name for path in (BENCHMARK / "cases").glob("*/case.json")
            }
            self.assertEqual({item["source_case_id"] for item in mapping}, expected_case_ids)

    def test_packet_refuses_to_overwrite_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            packet.mkdir()
            with self.assertRaisesRegex(ValueError, "already exists"):
                build_review_packet(BENCHMARK, packet, root / "key.json")


if __name__ == "__main__":
    unittest.main()
