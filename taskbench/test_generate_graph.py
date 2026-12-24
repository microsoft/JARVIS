import json
import os
import tempfile
import unittest

from click.testing import CliRunner

import generate_graph as gg


TOOL_DESC = {
    "nodes": [
        {"id": "A", "desc": "a", "input-type": [], "output-type": ["text"]},
        {"id": "B", "desc": "b", "input-type": ["text"], "output-type": []},
    ]
}


class GenerateGraphOutputTest(unittest.TestCase):
    def test_explicit_tool_desc_keeps_input_and_writes_graph_desc(self):
        with tempfile.TemporaryDirectory() as tmp:
            tool_file = os.path.join(tmp, "tool_desc.json")
            with open(tool_file, "w", encoding="utf-8") as f:
                json.dump(TOOL_DESC, f, indent=2)
            result = CliRunner().invoke(
                gg.generate_graph,
                ["--tool_desc", tool_file, "--dependency_type", "resource"],
            )
            self.assertEqual(result.exit_code, 0, result.output)
            with open(tool_file, encoding="utf-8") as f:
                self.assertEqual(json.load(f), TOOL_DESC)
            graph_file = os.path.join(tmp, "graph_desc.json")
            self.assertTrue(os.path.exists(graph_file))
            with open(graph_file, encoding="utf-8") as f:
                graph = json.load(f)
            self.assertEqual([n["id"] for n in graph["nodes"]], ["A", "B"])
            self.assertEqual(graph["links"], [{"source": "A", "target": "B", "type": "text"}])

    def test_relative_tool_desc_uses_data_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tool_file = os.path.join(tmp, "tool_desc.json")
            with open(tool_file, "w", encoding="utf-8") as f:
                json.dump(TOOL_DESC, f, indent=2)
            result = CliRunner().invoke(
                gg.generate_graph,
                ["--tool_desc", "tool_desc.json", "--data_dir", tmp, "--dependency_type", "resource"],
            )
            self.assertEqual(result.exit_code, 0, result.output)
            with open(tool_file, encoding="utf-8") as f:
                self.assertEqual(json.load(f), TOOL_DESC)
            self.assertTrue(os.path.exists(os.path.join(tmp, "graph_desc.json")))


if __name__ == "__main__":
    unittest.main()
