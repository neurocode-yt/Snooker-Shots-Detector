import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import json

import desk


class Tests(unittest.TestCase):
    def test_search(self):
        item = dict(name="Editor", kind="App", note="Highlights", star=True)
        items = [item, dict(name="Editor", kind="Folder")]
        self.assertEqual(desk.selected(items, "Favorites", "EDITOR"), [item])
        self.assertEqual(desk.selected(items, "All projects", " high "), [item])
        self.assertEqual(desk.selected(items, "Folder", ""), items[1:])

    def test_save(self):
        with TemporaryDirectory() as folder, patch.object(desk, "DATA", Path(folder)/"desk.json"):
            desk.save([])
            desk.save(["★"])
            self.assertEqual(json.loads(desk.DATA.read_text()), ["★"])

    @patch("desk.os.startfile")
    def test_folder(self, start):
        desk.launch(dict(kind="Folder", target=str(desk.ROOT)))
        start.assert_called_once_with(str(desk.ROOT), cwd=str(desk.ROOT.parent))

    @patch("desk.subprocess.run")
    def test_phone(self, run):
        run.return_value.returncode = 0
        run.return_value.stdout = "Events injected: 1"
        desk.launch(dict(kind="Android", target="org.example.app"))
        self.assertIn("org.example.app", run.call_args.args[0])

    def test_invalid_url(self):
        with self.assertRaises(ValueError):
            desk.launch(dict(kind="GitHub", target="file:///example"))
