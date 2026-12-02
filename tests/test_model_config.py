import unittest
from unittest.mock import patch
from helppilot import config

class ModelConfigurationTests(unittest.TestCase):
    def test_missing_fields_report_names_only(self):
        with patch.multiple(config, TRIAGE_MODEL='', QWEN_API_KEY='', QWEN_BASE_URL='', SOLVER_MODEL='solver', REVIEWER_MODEL='reviewer', DEEPSEEK_API_KEY='secret', DEEPSEEK_BASE_URL='https://example.com/v1'):
            self.assertEqual(config.model_config_errors(), ['TRIAGE_MODEL', 'QWEN_API_KEY', 'QWEN_BASE_URL'])

    def test_roles_use_separate_providers(self):
        with patch.multiple(config, TRIAGE_MODEL='qwen-test', QWEN_API_KEY='q-key', QWEN_BASE_URL='https://q.example/v1', SOLVER_MODEL='deepseek-test', REVIEWER_MODEL='deepseek-review', DEEPSEEK_API_KEY='d-key', DEEPSEEK_BASE_URL='https://d.example/v1'):
            q = config.model_settings('triage')
            d = config.model_settings('solver')
            self.assertEqual((q['model'], q['api_key']), ('qwen-test', 'q-key'))
            self.assertEqual((d['model'], d['api_key']), ('deepseek-test', 'd-key'))
            self.assertEqual(config.model_settings('reviewer')['model'], 'deepseek-review')
            with self.assertRaises(ValueError):
                config.model_settings('unknown')

if __name__ == '__main__':
    unittest.main()
