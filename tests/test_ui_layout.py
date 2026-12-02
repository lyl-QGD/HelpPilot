import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

class WorkbenchLayoutTests(unittest.TestCase):
    def test_customer_workbench_and_new_conversation_keep_batch(self):
        at=AppTest.from_file(Path('app.py').resolve()).run(timeout=40)
        self.assertFalse(at.exception)
        self.assertEqual(at.title[0].value,'智能客服助手')
        self.assertEqual(len(at.sidebar),0)
        batch=at.session_state.test_batch_id
        next(b for b in at.button if b.label=='新建对话').click().run(timeout=40)
        self.assertEqual(at.session_state.test_batch_id,batch)
        self.assertTrue(any(b.label=='生成最新测试记录 Excel' for b in at.button))
        next(b for b in at.button if b.label=='生成最新测试记录 Excel').click().run(timeout=40)
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state.test_export)
        self.assertEqual(at.session_state.test_export_batch,batch)
        at.session_state.messages=[{'role':'user','content':'退款多久？'},{'role':'assistant','content':'退款需要5至7个工作日。'}]
        at.run(timeout=40)
        self.assertEqual(len(at.chat_message),2)
        at.radio[0].set_value('🧑‍💼 员工').run(timeout=40)
        self.assertFalse(at.exception)
        self.assertTrue(any(s.value=='审批工作台' for s in at.subheader))
        self.assertEqual(at.session_state.test_batch_id,batch)
