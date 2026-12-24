"""Keep the original PTFS v1 evaluator behavior visible for future comparisons."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ptfs.schemas import TaskRecord
from ptfs.tasks import verify_completion


class LegacyVerifierTests(unittest.TestCase):
    def test_exact_match_can_leave_trailing_text(self):
        task = TaskRecord(id="sort-312", split="example", family="transformation",
                          template_id="sort_asc", difficulty=1,
                          instruction="Sort [3,1,2] in ascending order.", expected_answer=[1, 2, 3])
        valid = '{"answer":[1,2,3]}'
        for reply, exact, clean, reward in [
            (valid, True, True, 1.0),
            (valid + " extra", True, False, .9),
            ("extra " + valid, False, False, 0.0),
            ('{"answer":[1,3,2]}', False, True, .35),
            ('{"answer":[true,2,3]}', False, True, .35),
            ('{"answer":[1.0,2,3]}', True, True, 1.0),
            ('{"answer":[],"answer":[1,2,3]}', True, True, 1.0),
        ]:
            with self.subTest(reply=reply):
                result = verify_completion(task, reply)
                self.assertEqual(result.exact_correct, exact)
                self.assertEqual(result.no_extra_text, clean)
                self.assertAlmostEqual(result.reward, reward)
