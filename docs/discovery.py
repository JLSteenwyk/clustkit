"""Keep page metadata, sitemap and plain-text documentation links in sync."""

import json
from pathlib import Path
from shutil import copyfile
from urllib.parse import urljoin
from xml.etree import ElementTree as ET

from bs4 import BeautifulSoup
from markdownify import markdownify

BASE = "https://jlsteenwyk.com/clustkit/"
REPO = "https://github.com/JLSteenwyk/clustkit"
PYPI = "https://pypi.org/project/clustkit/"
PAGES = {
    "index": (
        "ClustKIT — Protein sequence clustering",
        "Cluster protein sequences from FASTA or FASTQ files with ClustKIT. Run a six-protein example and export cluster assignments and representative sequences.",
    ),
    "getting_started/index": (
        "Install ClustKIT and run your first protein clustering analysis",
        "Install ClustKIT with pip or from source, check the indexed CPU engine, and interpret clusters.tsv, representatives.fasta and run_info.json.",
    ),
    "agents/index": (
        "Automate protein clustering with Python and AI agents — ClustKIT",
        "Run ClustKIT in a workflow, check expected protein clusters with Python and find machine-readable documentation, example data and citation metadata.",
    ),
    "tutorials/index": (
        "Protein clustering tutorials — ClustKIT",
        "Run ClustKIT at low sequence identity, compare clustering methods, use GPU acceleration, select representatives and export CD-HIT-compatible output.",
    ),
    "advanced/index": (
        "ClustKIT command-line options and identity thresholds",
        "Set sequence identity, alignment coverage, clustering method and thread count. Learn when ClustKIT uses weighted Leiden or checks each representative.",
    ),
    "frequently_asked_questions/index": (
        "Protein clustering FAQ — ClustKIT",
        "How does ClustKIT compare with CD-HIT and MMseqs2? Find answers about identity cutoffs, representative selection, memory use and GPU requirements.",
    ),
    "performance_assessment/index": (
        "ClustKIT benchmarks and reproducibility",
        "Identify the benchmarked ClustKIT build, check the indexed CPU engine and reproduce the graph library versions used for protein clustering.",
    ),
    "about/index": (
        "About ClustKIT — Developer and support",
        "Find the developer of ClustKIT, report a protein clustering issue on GitHub or contact Jacob L. Steenwyk.",
    ),
    "change_log/index": (
        "ClustKIT release notes",
        "Track changes to protein clustering algorithms, identity and coverage settings, native CPU support and command-line options in ClustKIT.",
    ),
    "other_software/index": (
        "Related phylogenetics tools — ClipKIT and PhyKIT",
        "Explore ClipKIT for trimming multiple sequence alignments and PhyKIT for analyzing alignments and phylogenetic trees after protein clustering.",
    ),
}


def url(name):
    if name == "index" or name.endswith("/index"):
        return BASE + name.removesuffix("index")
    return BASE + name + ".html"


def software(app):
    return {
        "@context": "https://schema.org",
        "@type": ["SoftwareApplication", "SoftwareSourceCode"],
        "@id": BASE + "#software",
        "name": app.config.project,
        "url": BASE,
        "description": PAGES["index"][1],
        "applicationCategory": "ScienceApplication",
        "softwareVersion": app.config.release,
        "programmingLanguage": ["Python", "C++"],
        "license": REPO + "/blob/main/LICENSE",
        "codeRepository": REPO,
        "downloadUrl": PYPI,
        "softwareHelp": {"@type": "WebPage", "url": url("agents/index")},
        "runtimePlatform": "Python 3.10 or newer",
        "isAccessibleForFree": True,
        "releaseNotes": url("change_log/index"),
        "image": BASE + "_static/img/logo.png",
        "author": {"@type": "Person", "name": "Jacob L. Steenwyk", "url": "https://jlsteenwyk.com/"},
    }


def page_context(app, name, template, context, doctree):
    if name not in PAGES:
        return
    heading, description = PAGES[name]
    data = software(app)
    if name != "index":
        data = {
            "@context": "https://schema.org",
            "@type": "TechArticle",
            "headline": heading,
            "description": description,
            "url": url(name),
            "inLanguage": "en",
            "about": {"@id": data["@id"], "name": data["name"], "url": BASE},
            "isPartOf": {"@type": "WebSite", "name": "ClustKIT documentation", "url": BASE},
        }
    context.update(
        pageurl=url(name), heading=heading, summary=description,
        markdown_url=BASE + name + ".md", structured=data,
        social_image=BASE + "_static/img/logo.png",
    )


def export_markdown(app, name):
    """Render only article content, with links usable outside the website."""
    path = Path(app.builder.get_outfilename(name))
    article = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser").select_one('[role="main"]')
    for anchor in article.select(".headerlink"):
        anchor.decompose()
    for tag in article.select("[href], [src]"):
        for attr in ("href", "src"):
            if tag.has_attr(attr):
                tag[attr] = urljoin(url(name), tag[attr])
    for block in article.select("pre"):
        wrapper = block.find_parent(class_=lambda c: c and c.startswith("highlight-"))
        if wrapper:
            block["lang"] = wrapper["class"][0].removeprefix("highlight-")
    text = markdownify(
        str(article), heading_style="ATX", bullets="-", escape_underscores=False,
        code_language_callback=lambda pre: pre.get("lang", ""),
    ).strip()
    page = f"{text}\n\n[Source]({url(name)})\n"
    (Path(app.outdir) / (name + ".md")).write_text(page, encoding="utf-8")
    return page


def write_indexes(app, exception):
    if exception or app.builder.name not in {"html", "dirhtml"}:
        return
    missing = app.env.found_docs - PAGES.keys()
    if missing:
        from sphinx.util import logging
        logging.getLogger(__name__).warning("Add page summaries for %s", sorted(missing))
    out = Path(app.outdir)
    docs = Path(app.srcdir)
    for filename in ("AGENTS.md", "CITATION.cff"):
        copyfile(docs.parent / filename, out / filename)
    for filename in ("example.fasta", "example.json"):
        copyfile(docs / "getting_started" / filename, out / filename)
    root = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    pages = []
    lines = [
        "# ClustKIT", "", "> " + PAGES["index"][1], "", "## Agent resources", "",
        f"- [Repository instructions]({BASE}AGENTS.md)",
        f"- [Full documentation]({BASE}llms-full.txt)",
        f"- [Example proteins]({BASE}example.fasta)",
        f"- [Example command and expected clusters]({BASE}example.json)",
        f"- [Citation]({BASE}CITATION.cff)",
        f"- [Software metadata]({BASE}software.jsonld)",
        "", "## Documentation", "",
    ]
    for name, (title, description) in PAGES.items():
        if name not in app.env.found_docs:
            continue
        ET.SubElement(ET.SubElement(root, "url"), "loc").text = url(name)
        pages.append(export_markdown(app, name))
        lines.append(f"- [{title}]({BASE}{name}.md) — {description} ([HTML]({url(name)}))")
    (out / "llms-full.txt").write_text("\n---\n\n".join(pages), encoding="utf-8")
    lines.extend(["", "## Software", "", f"- [Source code]({REPO})",
                  f"- [Python package]({PYPI})",
                  f"- [Release {app.config.release}]({REPO}/releases/tag/v{app.config.release})"])
    ET.ElementTree(root).write(out / "sitemap.xml", encoding="utf-8", xml_declaration=True)
    (out / "llms.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "software.jsonld").write_text(json.dumps(software(app), indent=2) + "\n", encoding="utf-8")


def setup(app):
    app.connect("html-page-context", page_context)
    app.connect("build-finished", write_indexes)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
