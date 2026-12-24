import unittest

from easytool.util import available_tools, tool_directory


class ToolBenchSelectionTests(unittest.TestCase):
    def test_exhausted(self):
        self.assertEqual(available_tools([], []), {})
        self.assertEqual(available_tools([{2: 'used'}], ['2']), {})

    def test_only_remaining_candidates(self):
        tools = available_tools([{2: 'used'}, {'4': 'remaining'}], ['2'])
        self.assertEqual(tools, {'4': 'remaining'})

    def test_explicit_directory(self):
        tool = {'tool_name': 'My Tool', 'standardized_name': 'custom_dir'}
        self.assertEqual(tool_directory('7', tool), 'custom_dir')

    def test_display_name_is_not_a_directory(self):
        with self.assertRaisesRegex(ValueError, '7.*standardized_name'):
            tool_directory('7', {'tool_name': 'My Tool'})


if __name__ == '__main__':
    unittest.main()
