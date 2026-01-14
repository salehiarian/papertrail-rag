from __future__ import annotations

import os
import sys

# Ensure the package under src/ is importable for autodoc
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

project = "lit_assistant"
author = "Arian"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

napoleon_google_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True

templates_path = ["_templates"]
html_static_path = ["_static"]
html_theme = "alabaster"
