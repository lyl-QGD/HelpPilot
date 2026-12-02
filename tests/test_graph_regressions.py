import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from helppilot import graph

class GraphRegressionTests(unittest.TestCase):
    def test_reviewer_rejects_contradictory_model_verdict(self):
        model=SimpleNamespace(invoke=lambda _:SimpleNamespace(content=json.dumps({'grounded':False,'citations_ok':True,'pii_found':False,'approved':True})))
        with patch.object(graph,'_llm',return_value=model):
            result=graph.reviewer_node({'proposed_response':'到账需5天[账户与支付]','retrieved':[{'doc_id':'账户与支付','text':'需1至3天'}]})
        self.assertFalse(result['review']['approved'])
        self.assertEqual(result['retries'],1)
    def test_no_retrieval_cannot_bypass_chinese_citation_check(self):
        model=SimpleNamespace(invoke=lambda _:SimpleNamespace(content=json.dumps({'grounded':True,'citations_ok':True,'pii_found':False,'approved':True})))
        with patch.object(graph,'_llm',return_value=model):
            result=graph.reviewer_node({'proposed_response':'退款需5天[退款政策]','retrieved':[]})
        self.assertFalse(result['review']['approved'])
    def test_turn_id_changes_for_new_questions(self):
        a=graph._fresh_turn_state('转人工','c','same-thread')
        b=graph._fresh_turn_state('转人工','c','same-thread')
        self.assertNotEqual(a['turn_id'],b['turn_id'])
    def test_escalation_creates_ticket_and_supplies_hours(self):
        with patch.object(graph.db,'ensure_escalation_ticket',return_value='ESC-test') as create, patch.object(graph.db,'save_response'),patch.object(graph.tools,'send_reply'):
            result=graph.respond_node({'route':'escalate_to_human','thread_id':'same','turn_id':'one','customer_id':'c','query':'几点上班'})
        create.assert_called_once_with('one','same','c','几点上班')
        self.assertIn('上午9点至下午6点',result['final_reply'])
    def test_unapproved_reply_never_sent_even_if_retries_missing(self):
        with patch.object(graph.db,'ensure_escalation_ticket',return_value='ESC-test'),patch.object(graph.db,'save_response'),patch.object(graph.tools,'send_reply'):
            result=graph.respond_node({'thread_id':'same','turn_id':'one','customer_id':'c','query':'问题','proposed_response':'错误答案','review':{'approved':True,'grounded':False,'citations_ok':True,'pii_found':False}})
        self.assertTrue(result['escalated'])
        self.assertNotIn('错误答案',result['final_reply'])
