import unittest

from relic_rag.evaluation import numeric_flags
from relic_rag.inference import answer, json_object
from relic_rag.retrieval import BM25, retrieval_scores, tokens


class Meter:
    def __init__(self, output):
        self.output = output

    def context(self, ranked, budget):
        return [{'label':'E1', **record} for record in ranked]

    def messages(self, messages, max_new, max_input):
        self.messages_used = messages
        return self.output, 9


class FakeCorpus:
    def retrieve(self, query, method, k):
        return [] if method == 'direct' else [{'passage_id':'a:desc','text':'證據文字'}]


class TestCore(unittest.TestCase):
    def test_fuzzy_braces_recovery(self):
        self.assertEqual(json_object('bad { brace\n{"ok": true}')['ok'], True)
        self.assertIsNone(json_object('证据不足。'))

    def test_chinese_and_zero_bm25(self):
        self.assertIn('铜器', tokens('銅器 E12.3'))
        self.assertIn('12.3', tokens('銅器 E12.3'))
        model = BM25([{'text':'銅器銘文三字'},{'text':'陶瓷彩繪釉'}])
        self.assertGreater(*model.scores('铜器铭文'))
        self.assertEqual(float(model.scores('qqzz').sum()), 0)

    def test_two_evidence_groups_and_alternatives(self):
        gold = {'evidence_groups': [['a','alternate'],['b']]}
        self.assertEqual(retrieval_scores(gold, ['none','alternate']), (.5,.5))
        self.assertEqual(retrieval_scores(gold, ['alternate','b']), (1,1))
        self.assertIsNone(retrieval_scores({'evidence_groups':[]}, ['a']))

    def test_citations_cannot_escape_prompt(self):
        settings={'k':8,'evidence_token_budget':2048,'max_new_tokens':256,'max_input_tokens':3840}
        model = Meter('{"status":"answer","answer":"资料说明","citations":["E1","E2","E1"]}')
        out = answer(model, FakeCorpus(), '测试题', 'hybrid', settings)
        self.assertEqual(out['citations'], ['a:desc'])
        self.assertEqual(out['invalid_citations'], ['E2'])
        self.assertIn('證據文字', model.messages_used[-1]['content'])
        out = answer(model, FakeCorpus(), '测试题', 'direct', settings)
        self.assertFalse(out['format_ok'])
        self.assertEqual(out['citations'], [])

    def test_numeric_flags_equal_decimal(self):
        self.assertEqual(numeric_flags('口径 2 公分','口径 2.0 公分',True),[])
        self.assertEqual(numeric_flags('口径 2 公分','口径 4.1 公分',True),['4.1'])


if __name__=='__main__':
    unittest.main()
