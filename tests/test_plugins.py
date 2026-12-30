# Copyright (c) 2023 Two Sigma Investments, LP.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib
from importlib.metadata import EntryPoint

import twosigma.memento as memento


def _entry_points_for(monkeypatch, *entry_points):
    class FakeEntryPoints(tuple):
        def select(self, group):
            return tuple(e for e in self if e.group == group)

    monkeypatch.setattr(memento, "entry_points", lambda: FakeEntryPoints(entry_points))


def _record_imports(monkeypatch):
    imported = []
    monkeypatch.setattr(importlib, "import_module", imported.append)
    return imported


class TestPlugins:
    """Class to test loading of Memento plugins."""

    def test_import_with_installed_entry_points(self):
        # Importing twosigma.memento loads plugins from the real entry points of
        # the environment, so this fails if the lookup is incompatible with it.
        memento._load_plugins()

    def test_load_plugins_imports_only_plugin_group(self, monkeypatch):
        _entry_points_for(
            monkeypatch,
            EntryPoint("my_plugin", "x", "twosigma.memento.plugin"),
            EntryPoint("other", "y", "console_scripts"),
        )
        imported = _record_imports(monkeypatch)

        memento._load_plugins()

        assert ["my_plugin"] == imported

    def test_load_plugins_with_dict_of_groups(self, monkeypatch):
        # Python 3.8 and 3.9 return a dict of groups
        monkeypatch.setattr(
            memento,
            "entry_points",
            lambda: {
                "twosigma.memento.plugin": [
                    EntryPoint("my_plugin", "x", "twosigma.memento.plugin")
                ],
                "console_scripts": [EntryPoint("other", "y", "console_scripts")],
            },
        )
        imported = _record_imports(monkeypatch)

        memento._load_plugins()

        assert ["my_plugin"] == imported
