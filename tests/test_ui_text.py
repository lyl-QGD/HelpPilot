import unittest
from helppilot.ui_text import display_text

class ChineseDisplayTests(unittest.TestCase):
    def test_translate_status_without_changing_ids(self):
        self.assertEqual(display_text('lost'), '包裹丢失')
        self.assertEqual(display_text('use_tools'), '查询订单或调用工具')
        self.assertEqual(display_text('Wireless Headphones'), '无线头戴式耳机')
        self.assertEqual(display_text('ORD-5001'), 'ORD-5001')

if __name__ == '__main__':
    unittest.main()
