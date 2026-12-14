import ast
import json
from pathlib import Path
import unittest

# Execute the actual notebook definitions, without running model downloads/inference.
notebook = json.loads((Path(__file__).parent / 'rag_search_lab3.ipynb').read_text(encoding='utf-8'))
nodes = []
for cell in notebook['cells']:
    if cell['cell_type'] != 'code':
        continue
    for node in ast.parse(''.join(cell['source'])).body:
        if isinstance(node, ast.FunctionDef) and node.name == 'rag_answer':
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'REFUSAL' for t in node.targets):
            nodes.append(node)
assert len(nodes) == 2, 'Expected exactly one notebook REFUSAL and rag_answer definition'
namespace = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), '<notebook>', 'exec'), namespace)
rag_answer, REFUSAL = namespace['rag_answer'], namespace['REFUSAL']


class GateTests(unittest.TestCase):
    def test_helper_matches_notebook_definitions(self):
        helper = ast.parse((Path(__file__).parent / 'rag_gate.py').read_text(encoding='utf-8'))
        self.assertEqual([ast.dump(node, include_attributes=False) for node in helper.body if isinstance(node, (ast.Assign, ast.FunctionDef))],
                         [ast.dump(node, include_attributes=False) for node in nodes])

    def test_empty_never_calls_model(self):
        def search(q, k, correct):
            return q, [{'score': 0.49}]
        def forbidden(*args):
            self.fail('model called on empty filtered list')
        self.assertEqual(rag_answer('q', search, forbidden, 0.5), {'answer': REFUSAL, 'sources': []})

    def test_threshold_inclusive_and_filters_all_hits(self):
        def search(q, k, correct):
            self.assertEqual((q, k, correct), ('q', 3, False))
            return q, [{'score': .49}, {'score': .5}, {'score': .8}]
        result = rag_answer('q', search, lambda q, hits: str(len(hits)), .5, k=3)
        self.assertEqual(result['answer'], '2')
        self.assertEqual([x['score'] for x in result['sources']], [.5, .8])

    def test_no_hits(self):
        self.assertEqual(rag_answer('q', lambda *a, **k: ('q', []),
                                    lambda *a: self.fail('model called'), 0)['answer'], REFUSAL)

if __name__ == '__main__':
    unittest.main()
