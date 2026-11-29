"""Every page must render without an exception, and the main buttons must work."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from dm import cleaning, data

ROOT = Path(__file__).parent.parent
PAGES = ["home", "load", "insights", "clean", "explore", "preprocess", "classify", "cluster", "rules", "report"]


def open_page(name, demo="anti"):
    at = AppTest.from_file(str(ROOT / "views" / f"{name}.py"), default_timeout=120)
    raw = data.demo_antibiogram(200) if demo == "anti" else data.demo_iris()
    df = cleaning.clean_antibiogram(raw)[0] if demo == "anti" else raw
    at.session_state["raw"], at.session_state["df"] = raw, df
    at.session_state["name"], at.session_state["log"] = demo, []
    return at.run()


def click(at, label):
    next(b for b in at.button if b.label == label).click()
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("demo", ["anti", "iris"])
@pytest.mark.parametrize("name", [p for p in PAGES if p != "home"])
def test_page_renders(name, demo):
    assert not open_page(name, demo).exception


def test_cleaning_button():
    click(open_page("clean"), "Apply cleaning")


@pytest.mark.parametrize("demo", ["anti", "iris"])
def test_classification_flow(demo):
    at = click(open_page("classify", demo), "Train and compare")
    assert "results" in at.session_state
    for label in ["Run cross-validation", "Run grid search", "Draw learning curve",
                  "Compute permutation importance", "Predict"]:
        click(at, label)


def test_cluster_and_benchmark():
    at = click(open_page("cluster", "iris"), "Cluster")
    assert "clusters" in at.session_state
    click(open_page("rules"), "Run benchmark")
