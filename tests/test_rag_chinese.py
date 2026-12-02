import unittest
from unittest.mock import patch
from helppilot import rag

class ChineseRetrievalTests(unittest.TestCase):
    def test_chinese_sentences_and_long_sentence_are_bounded(self):
        text='第一句。第二句！第三句？'+('长'*35)
        chunks=rag._chunk(text,max_chars=10)
        self.assertTrue(all(len(c)<=10 for c in chunks))
        self.assertEqual(''.join(chunks),text)
    def test_index_fingerprint_changes_with_embedding(self):
        with patch.object(rag.config,'EMBEDDING_MODEL','different-model'):
            other=rag._index_name()
        self.assertNotEqual(other,rag._index_name())
    def test_query_and_passage_prefix(self):
        with patch.object(rag.config,'EMBEDDING_MODEL','intfloat/multilingual-e5-small'):
            self.assertEqual(rag._embedding_texts(['问题'],True),['query: 问题'])
            self.assertEqual(rag._embedding_texts(['原文'],False),['passage: 原文'])
