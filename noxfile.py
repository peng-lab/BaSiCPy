"""Nox automation file."""

import platform
import shutil
from pathlib import Path

from nox import Session, session

python_versions = ["3.13", "3.12", "3.11", "3.10", "3.9"]
docs_python_version = "3.11"


@session(python=python_versions)
def tests(session: Session) -> None:
    """Run the test suite."""
    session.install(".")
    session.install(
        "pytest",
        "pytest-benchmark",
        "pytest-datadir",
        "pytest-cov",
        "xdoctest",
    )
    session.run("pytest", "--runslow")


@session(python=docs_python_version)
def docs(session: Session) -> None:
    """Build and serve the documentation with live reloading on file changes."""
    args = session.posargs or [
        "-a",
        "-E",
        "--open-browser",
        "docs",
        "docs/_build",
        "--watch",
        "src",
    ]
    session.install("-e", ".")
    session.install("-r", "docs/requirements.txt")
    session.install("sphinx", "sphinx-autobuild")

    build_dir = Path("docs", "_build")
    if build_dir.exists():
        shutil.rmtree(build_dir)

    session.run("sphinx-autobuild", *args)


@session(name="docs-build", python=docs_python_version)
def docs_build(session):
    session.install("-r", "docs/requirements.txt")

    session.install("-e", ".")

    session.run(
        "python",
        "-c",
        "import pydantic, sphinxcontrib.autodoc_pydantic as ap; "
        "print('pydantic', pydantic.__version__); "
        "print('autodoc-pydantic', ap.__version__)",
    )

    build_dir = Path("docs", "_build")
    if build_dir.exists():
        shutil.rmtree(build_dir)

    session.run("sphinx-build", "-b", "html", "-n", "-T", "docs", "docs/_build")
