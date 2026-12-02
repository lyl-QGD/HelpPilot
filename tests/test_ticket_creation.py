from test_records import TestAutomaticRecords
from helppilot import db

class TicketCreationTests(TestAutomaticRecords):
    def test_distinct_turns_and_replay(self):
        with db.get_conn() as conn:
            conn.execute("INSERT INTO customers VALUES('c','test','test@example.com','now')")
        a=db.ensure_escalation_ticket('turn-1','ui-same','c','问题一')
        b=db.ensure_escalation_ticket('turn-2','ui-same','c','问题二')
        again=db.ensure_escalation_ticket('turn-1','ui-same','c','问题一')
        self.assertNotEqual(a,b)
        self.assertEqual(a,again)
        with db.get_conn() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM tickets').fetchone()[0],2)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM actions_log WHERE action='create_ticket'").fetchone()[0],2)
