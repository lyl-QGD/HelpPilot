import unittest
from helppilot.reply_checks import normalize_review, format_sources

class ReplyChecksTests(unittest.TestCase):
    def test_ungrounded_cannot_be_approved(self):
        verdict=normalize_review({'approved':True,'grounded':False,'citations_ok':True,'pii_found':False},'到账需一天[账户与支付]',[{'doc_id':'账户与支付'}])
        self.assertIs(verdict['approved'],False)
    def test_invalid_chinese_reference_rejected(self):
        verdict=normalize_review({'approved':True,'grounded':True,'citations_ok':True,'pii_found':False},'可退款[退货政策]',[{'doc_id':'退款政策'}])
        self.assertIs(verdict['approved'],False)
        self.assertIn('退货政策',verdict['reason'])
    def test_string_booleans_and_missing_fields_fail_closed(self):
        for v in [{'approved':'true','grounded':True,'citations_ok':True,'pii_found':False}, {'approved':True}]:
            self.assertFalse(normalize_review(v,'你好',[])['approved'])
    def test_valid_reference_and_single_footer(self):
        verdict={'approved':True,'grounded':True,'citations_ok':True,'pii_found':False}
        self.assertTrue(normalize_review(verdict,'退款需5天[退款政策]',[{'doc_id':'退款政策'}])['approved'])
        text,cited=format_sources('退款需5天[退款政策]\n\n参考来源：[退款政策]\n\n参考来源：[退款政策]',['退款政策'])
        self.assertEqual(text.count('参考来源：'),1)
        self.assertEqual(cited,['退款政策'])
        self.assertIn('退款需5天[退款政策]',text)
    def test_no_retrieval_unknown_reference_still_fails(self):
        verdict={'approved':True,'grounded':True,'citations_ok':True,'pii_found':False}
        self.assertFalse(normalize_review(verdict,'退款[退款政策]',[])['approved'])
