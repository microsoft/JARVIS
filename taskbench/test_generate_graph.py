import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().with_name("generate_graph.py")


class GenerateGraphTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "tool_desc.json"

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args], cwd=self.root,
            capture_output=True, text=True,
        )

    def test_explicit_input_is_preserved_for_both_graph_types(self):
        for dataset, mode in [("data_huggingface", "resource"), ("data_dailylifeapis", "temporal")]:
            with self.subTest(mode=mode):
                folder = self.root / dataset
                folder.mkdir(parents=True)
                source = folder / "tool_desc.json"
                original = (SCRIPT.parent / dataset / source.name).read_bytes()
                source.write_bytes(original)
                result = self.run_cli("--tool_desc", source, "--dependency_type", mode)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(source.read_bytes(), original)
                graph = json.loads((folder / "graph_desc.json").read_bytes())
                expected = (SCRIPT.parent / dataset / "graph_desc.json").read_bytes()
                self.assertEqual(graph, json.loads(expected))

    def test_data_dir_reads_tool_description(self):
        original = (SCRIPT.parent / "data_multimedia" / self.source.name).read_bytes()
        self.source.write_bytes(original)
        result = self.run_cli("--data_dir", ".")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.source.read_bytes(), original)
        expected = (SCRIPT.parent / "data_multimedia" / "graph_desc.json").read_bytes()
        self.assertEqual(json.loads((self.root / "graph_desc.json").read_bytes()), json.loads(expected))

    def test_legacy_tools_filename(self):
        directory = self.root / "tools"
        directory.mkdir()
        source = directory / "tools.json"
        source.write_text('{"nodes":[{"id":"a","desc":"A"}]}')
        result = self.run_cli("--tool_desc", source, "--dependency_type", "temporal")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((directory / "graph.json").read_bytes())["links"], [])

    def test_refuses_output_that_is_the_input(self):
        source = self.root / "graph_desc.json"
        original = b'{"nodes":[{"id":"a","desc":"A"}]}'
        source.write_bytes(original)
        result = self.run_cli("--tool_desc", source, "--dependency_type", "temporal")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("would overwrite", result.stderr)
        self.assertEqual(source.read_bytes(), original)
