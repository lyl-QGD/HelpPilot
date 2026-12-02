import ast
from pathlib import Path
import unittest
from unittest.mock import Mock

class EmptyCustomersTests(unittest.TestCase):
    def test_empty_customers_stop_before_selector(self):
        tree = ast.parse(Path('app.py').read_text(encoding='utf-8-sig'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'resolve_customer')
        class PageStopped(Exception):
            pass
        st = Mock()
        st.stop.side_effect = PageStopped
        st.selectbox.side_effect = AssertionError('Empty customer selector must not render')
        with self.assertRaises(PageStopped):
            namespace = {'st': st, 'list_customers': lambda: []}
            exec(compile(ast.Module(body=[function], type_ignores=[]), 'app.py', 'exec'), namespace)
            namespace['resolve_customer']()
        st.warning.assert_called_once()

if __name__ == '__main__':
    unittest.main()
