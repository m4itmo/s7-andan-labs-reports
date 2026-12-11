import json
import unittest
from pathlib import Path


class NotebookChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nb = json.loads(Path(__file__).with_name('rag_search_lab3.ipynb').read_text())
        cls.code = '\n'.join(''.join(c['source']) for c in cls.nb['cells'] if c['cell_type'] == 'code')

    def test_title_free_comparison_runs_both_models(self):
        self.assertIn('title_free_results = []', self.code)
        self.assertIn('generate(question, h[\'text\'])', self.code)

    def test_typo_checks_and_truncation_guard_present(self):
        self.assertIn('typo_audit = []', self.code)
        self.assertIn('assert len(inputs[\'input_ids\'][0]) <= 512', self.code)

if __name__ == '__main__':
    unittest.main()
