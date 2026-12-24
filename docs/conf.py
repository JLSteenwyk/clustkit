# -*- coding: utf-8 -*-
#
# Configuration file for the Sphinx documentation builder.

from pathlib import Path
from runpy import run_path
import sys

# -- Path setup --------------------------------------------------------------

docs = Path(__file__).resolve().parent
sys.path.insert(0, str(docs))
import discovery


# -- Project information -----------------------------------------------------

project = "ClustKIT"
copyright = "2024 Jacob L. Steenwyk"
author = "Jacob L. Steenwyk <jlsteenwyk@gmail.com>"

# -- General configuration ---------------------------------------------------

extensions = ["sphinx.ext.githubpages", "discovery"]
release = run_path(str(docs.parent / "clustkit" / "__init__.py"))["__version__"]
html_baseurl = discovery.BASE
html_title = "ClustKIT documentation"

templates_path = ["_templates"]

source_suffix = ".rst"

master_doc = "index"

language = "en"

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "_ext"]

pygments_style = None


# -- Options for HTML output -------------------------------------------------

html_favicon = "_static/img/logo.png"

html_theme = "sphinx_rtd_theme"

html_theme_options = {
    "logo_only": True,
}
html_logo = "_static/img/logo.png"
html_show_sourcelink = False

html_static_path = ["_static"]



# -- Options for HTMLHelp output ---------------------------------------------

htmlhelp_basename = "clustkitdoc"


# -- Options for LaTeX output ------------------------------------------------

latex_elements = {}

latex_documents = [
    (
        master_doc,
        "clustkit.tex",
        "clustkit Documentation",
        "Jacob L. Steenwyk \\textless{}jlsteenwyk@gmail.com\\textgreater{}",
        "manual",
    ),
]


# -- Options for manual page output ------------------------------------------

man_pages = [(master_doc, "clustkit", "clustkit Documentation", [author], 1)]


# -- Options for Texinfo output ----------------------------------------------

texinfo_documents = [
    (
        master_doc,
        "clustkit",
        "clustkit Documentation",
        author,
        "clustkit",
        "Accurate protein sequence clustering.",
        "Miscellaneous",
    ),
]


# -- Options for Epub output -------------------------------------------------

epub_title = project

epub_exclude_files = ["search.html"]


# -- Setup -------------------------------------------------
def setup(app):
    app.add_css_file("custom.css")
    # Only the hosted docs should load the shared GA4 configuration.
    app.add_js_file(
        None,
        body="""if (location.hostname === 'jlsteenwyk.com') {
  const tag = document.createElement('script');
  tag.src = 'https://jlsteenwyk.com/assets/js/analytics.js';
  document.head.appendChild(tag);
}""",
    )
