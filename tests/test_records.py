import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from helppilot import config, db
from helppilot import test_records

class TestAutomaticRecords(unittest.TestCase):
    def setUp(self):
        import sqlite3
        class ClosingConnection(sqlite3.Connection):
            def __exit__(self, *args):
                try:
                    return super().__exit__(*args)
                finally:
                    self.close()
        import uuid
        self.path=Path('tests') / (uuid.uuid4().hex+'.sqlite')
        def connect():
            conn=sqlite3.connect(self.path, factory=ClosingConnection)
            conn.row_factory=sqlite3.Row
            return conn
        self.patch=patch.object(db,'get_conn',connect);self.patch.start();db.init_db()
    def tearDown(self):
        self.patch.stop();self.path.unlink(missing_ok=True)
    def test_success_and_resume_are_separate_durable_events(self):
        state={'query':'退款多久','route':'answer_directly','retrieved':[{'doc_id':'退款政策','text':'五至七天'}],'review':{'approved':True},'final_reply':'五至七天'}
        test_records.capture('t','提问','退款多久',lambda:{'status':'done','state':state},lambda:state)
        test_records.capture('t','批准','',lambda:{'status':'done','state':state},lambda:state)
        records=test_records.list_records()
        self.assertEqual(len(records),2)
        self.assertEqual(records[0]['query'],'退款多久')
        self.assertEqual(records[0]['phase'],'批准')
        self.assertIn('退款政策',records[1]['snapshot'])
    def test_exception_preserves_type_message_and_state(self):
        def fail():raise ValueError('test error')
        with self.assertRaises(ValueError):test_records.capture('t','提问','问题',fail,lambda:{'route':'use_tools'})
        row=test_records.list_records()[0]
        self.assertEqual(row['status'],'异常')
        self.assertIn('ValueError: test error',row['error'])
    def test_waiting_approval_and_tool_evidence(self):
        def operation():
            db.log_action('check_refund_policy', {'query':'退款'}, {'doc_ids':['退款政策']}, thread_id='refund-thread')
            db.record_approval('refund-thread','issue_refund',{'order_id':'order1','amount':10})
            return {'status':'interrupted','state':{'query':'退款','proposed_action':{'order_id':'order1','amount':10}}}
        test_records.capture('refund-thread','提问','退款',operation,lambda:{})
        row=test_records.list_records()[0]
        self.assertEqual(row['status'],'等待审批')
        import json
        self.assertEqual(json.loads(row['actions'])[0]['action'],'check_refund_policy')
        self.assertEqual(json.loads(row['approvals'])[0]['status'],'pending')
    def test_exception_does_not_attach_previous_question(self):
        def fail():raise RuntimeError('failed before state update')
        with self.assertRaises(RuntimeError):
            test_records.capture('t','提问','新问题',fail,lambda:{'query':'旧问题','final_reply':'旧答复'})
        import json
        self.assertEqual(json.loads(test_records.list_records()[0]['snapshot']),{})
    def test_export_contains_records_and_treats_formula_as_text(self):
        from io import BytesIO
        from openpyxl import load_workbook
        state={'query':'=1+1','final_reply':'=2+2'}
        test_records.capture('t','提问','=1+1',lambda:{'status':'done','state':state},lambda:state)
        w=load_workbook(BytesIO(test_records.export_excel()))
        self.assertEqual(w['测试记录'].max_row,2)
        self.assertNotEqual(w['测试记录'].cell(2,5).data_type,'f')


class TestRecordBatches(TestAutomaticRecords):
    def test_export_only_current_batch(self):
        from io import BytesIO
        from openpyxl import load_workbook
        for batch,query in [('old','旧问题'),('new','本轮问题')]:
            test_records.capture('same','提问',query,lambda q=query:{'status':'done','state':{'query':q}},lambda:{},batch_id=batch)
        rows=test_records.list_records(batch_id='new')
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['query'],'本轮问题')
        workbook=load_workbook(BytesIO(test_records.export_excel(batch_id='new')))
        self.assertEqual(workbook['测试记录'].max_row,2)
        self.assertEqual(workbook['测试记录'].cell(2,5).value,'本轮问题')
        self.assertEqual(len(test_records.list_records()),2)
        self.assertEqual(test_records.list_records(batch_id='empty'),[])
    def test_migrates_existing_table_without_dropping_records(self):
        test_records.capture('t','提问','旧问题',lambda:{'state':{}},lambda:{})
        with db.get_conn() as conn:
            conn.execute('DROP INDEX idx_test_records_batch')
            conn.execute('ALTER TABLE test_records DROP COLUMN batch_id')
        self.assertEqual(len(test_records.list_records()),1)
        self.assertEqual(test_records.list_records(batch_id='new'),[])
