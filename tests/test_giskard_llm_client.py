# -*- coding: utf-8 -*-
# ------------------------------------------------------------------------
#  Copyright by KNIME AG, Zurich, Switzerland
#  Website: http://www.knime.com; Email: contact@knime.com
#
#  This program is free software; you can redistribute it and/or modify
#  it under the terms of the GNU General Public License, Version 3, as
#  published by the Free Software Foundation.
#
#  This program is distributed in the hope that it will be useful, but
#  WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program; if not, see <http://www.gnu.org/licenses>.
#
#  Additional permission under GNU GPL version 3 section 7:
#
#  KNIME interoperates with ECLIPSE solely via ECLIPSE's plug-in APIs.
#  Hence, KNIME and ECLIPSE are both independent programs and are not
#  derived from each other. Should, however, the interpretation of the
#  GNU GPL Version 3 ("License") under any applicable laws result in
#  KNIME and ECLIPSE being a combined program, KNIME AG herewith grants
#  you the additional permission to use and propagate KNIME together with
#  ECLIPSE with only the license terms in place for ECLIPSE applying to
#  ECLIPSE and the GNU GPL Version 3 applying for KNIME, provided the
#  license terms of ECLIPSE themselves allow for the respective use and
#  propagation of ECLIPSE together with KNIME.
#
#  Additional permission relating to nodes for KNIME that extend the Node
#  Extension (and in particular that are based on subclasses of NodeModel,
#  NodeDialog, and NodeView) and that only interoperate with KNIME through
#  standard APIs ("Nodes"):
#  Nodes are deemed to be separate and independent programs and to not be
#  covered works.  Notwithstanding anything to the contrary in the
#  License, the License does not apply to Nodes, you are not required to
#  license Nodes under the License, and you are granted a license to
#  prepare and propagate Nodes, in each case even if such Nodes are
#  propagated with or for interoperation with KNIME.  The owner of a Node
#  may freely choose the license terms applicable to such Node, including
#  when such Node is propagated with or for interoperation with KNIME.
# ------------------------------------------------------------------------

"""
Tests for KnimeLLMClient to ensure it correctly implements the LLMClient interface.

After a giskard version bump, LLMClient gained a new abstract
method ``get_config``.  KnimeLLMClient did not implement it, causing a TypeError
when the Giskard nodes tried to instantiate it:

    TypeError: Can't instantiate abstract class KnimeLLMClient without an
    implementation for abstract method 'get_config'
"""

import sys
import types
import unittest
from unittest.mock import MagicMock

# ---------------------------------------------------------------------------
# 1. Apply the scipy compatibility patch so giskard can be imported on newer
#    scipy versions (AP-25545).
# ---------------------------------------------------------------------------
import scipy.stats.stats as _stats

if not hasattr(_stats, "Ks_2sampResult"):
    try:
        from scipy.stats._stats_py import Ks_2sampResult as _Ks_2sampResult

        _stats.Ks_2sampResult = _Ks_2sampResult
    except ImportError:
        pass

# ---------------------------------------------------------------------------
# 2. Stub out heavy KNIME / models dependencies that are unavailable outside
#    of the KNIME AP runtime so that _llm_client can be imported cleanly.
# ---------------------------------------------------------------------------
_knext_stub = types.ModuleType("knime.extension")
_knext_stub.ExecutionContext = MagicMock

_knime_stub = types.ModuleType("knime")
_knime_stub.extension = _knext_stub

sys.modules.setdefault("knime", _knime_stub)
sys.modules.setdefault("knime.extension", _knext_stub)

_models_base_stub = types.ModuleType("models.base")
_models_base_stub.LLMPortObject = MagicMock
_models_base_stub.OutputFormatOptions = MagicMock

_models_stub = types.ModuleType("models")
_models_stub.base = _models_base_stub

sys.modules.setdefault("models", _models_stub)
sys.modules.setdefault("models.base", _models_base_stub)

# Now we can safely import the module under test directly (bypassing the
# eval.giskard package __init__ which pulls in the full KNIME node graph).
import importlib.util as _ilu
import os as _os

_client_path = _os.path.join(
    _os.path.dirname(__file__), "..", "src", "eval", "giskard", "_llm_client.py"
)
_spec = _ilu.spec_from_file_location("eval.giskard._llm_client", _client_path)
_module = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_module)
KnimeLLMClient = _module.KnimeLLMClient


class TestKnimeLLMClientImplementsInterface(unittest.TestCase):
    """KnimeLLMClient must implement every abstract method of LLMClient."""

    def _make_client(self):
        port_object = MagicMock()
        ctx = MagicMock()
        return KnimeLLMClient(port_object, ctx)

    def test_can_be_instantiated(self):
        """Instantiation must not raise TypeError about unimplemented abstract methods."""
        # Before the fix this raised:
        #   TypeError: Can't instantiate abstract class KnimeLLMClient without
        #   an implementation for abstract method 'get_config'
        client = self._make_client()
        self.assertIsInstance(client, KnimeLLMClient)

    def test_get_config_returns_dict(self):
        """get_config() must return a dict (as required by the LLMClient contract)."""
        client = self._make_client()
        result = client.get_config()
        self.assertIsInstance(result, dict)


if __name__ == "__main__":
    unittest.main()
