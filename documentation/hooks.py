"""MkDocs hook: serve the repository's own Markdown as the site.

The site's pages are the files people already read on GitHub (README.md as
the home page, docs/*.md, CLAIMS.md, CHANGELOG.md, ROADMAP.md,
CONTRIBUTING.md), added here as virtual files so there is one copy of each.
Their relative links point at repository paths; links to another page of the
site are rewritten to that page, and links to any other repository file or
directory to its GitHub URL, so `mkdocs build --strict` passes. Pages written
for the site only live in documentation/docs/; they link to repository files
by their real relative path (../../docs/environment.md), rewritten the same way.
"""

from __future__ import annotations

import os
import posixpath
import re

from mkdocs.structure.files import File, Files

REPO_URL = "https://github.com/darg-labs/popgen"
ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))

# repository path -> site path (relative to docs_dir)
PAGES = {
    "README.md": "index.md",
    "docs/environment.md": "environment.md",
    "docs/baselines.md": "baselines.md",
    "docs/rl-libraries.md": "rl-libraries.md",
    "docs/architecture.md": "architecture.md",
    "docs/life-systems.md": "life-systems.md",
    "docs/plugin-guide.md": "plugin-guide.md",
    "docs/dsl-reference.md": "dsl-reference.md",
    "docs/deployment.md": "deployment.md",
    "CLAIMS.md": "claims.md",
    "CHANGELOG.md": "changelog.md",
    "ROADMAP.md": "roadmap.md",
    "CONTRIBUTING.md": "contributing.md",
}
ASSETS = {f"docs/assets/{n}": f"assets/{n}" for n in sorted(os.listdir(os.path.join(ROOT, "docs/assets")))}
MAPPED = {**PAGES, **ASSETS}
SITE_TO_REPO = {v: k for k, v in PAGES.items()}
SITE_DIR = "documentation/docs/"

_MD_LINK = re.compile(r"(\]\()([^)\s]+)(\))")
_HTML_ATTR = re.compile(r"""((?:src|href)=")([^"]+)(")""")


def on_files(files: Files, config) -> Files:
    for f in files:  # pages written for the site
        f.edit_uri = SITE_DIR + f.src_uri
    for repo_path, site_path in MAPPED.items():
        f = File.generated(config, site_path, abs_src_path=os.path.join(ROOT, repo_path))
        f.edit_uri = repo_path
        files.append(f)
    return files


def _rewrite(target: str, repo_path: str, site_path: str) -> str:
    if target.startswith(("#", "/")) or re.match(r"^[a-z][a-z0-9+.-]*:", target):
        return target
    path, sep, anchor = target.partition("#")
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(repo_path), path))
    if resolved.startswith("..") or resolved.startswith(SITE_DIR):
        return target  # outside the repository, or a page written for the site
    if resolved in MAPPED:
        rel = posixpath.relpath(MAPPED[resolved], posixpath.dirname(site_path) or ".")
        return rel + sep + anchor
    kind = "tree" if os.path.isdir(os.path.join(ROOT, resolved)) else "blob"
    return f"{REPO_URL}/{kind}/main/{resolved}" + sep + anchor


def on_page_markdown(markdown: str, page, config, files) -> str:
    site_path = page.file.src_uri
    repo_path = SITE_TO_REPO.get(site_path, SITE_DIR + site_path)

    def sub(m: re.Match) -> str:
        return m.group(1) + _rewrite(m.group(2), repo_path, site_path) + m.group(3)

    return _HTML_ATTR.sub(sub, _MD_LINK.sub(sub, markdown))
