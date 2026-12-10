from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

NOTEBOOKS = sorted((Path(__file__).parent.parent / "notebooks").glob("*.ipynb"))


def test_every_tutorial_is_found():
    assert [path.name for path in NOTEBOOKS] == [
        "01_meshing_basics.ipynb",
        "02_meniscus_strategies.ipynb",
        "03_cartilage_sheets.ipynb",
        "04_pipeline.ipynb",
    ]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_tutorial_runs_and_is_saved_without_outputs(path, tmp_path):
    notebook = nbformat.read(path, as_version=4)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    # Committed without outputs, so Colab opens them clean and diffs stay readable.
    assert all(not cell.outputs and cell.execution_count is None for cell in code)
    assert "colab.research.google.com/github/CompOrthoBiomech/kneemesh/blob/master/notebooks/" + path.name in notebook.cells[0].source

    NotebookClient(notebook, timeout=600, kernel_name="python3", store_widget_state=True, resources={"metadata": {"path": str(tmp_path)}}).execute()

    outputs = [output for cell in code for output in cell.outputs]
    assert not [output for output in outputs if output["output_type"] == "error"]
    assert any("application/vnd.jupyter.widget-view+json" in output.get("data", {}) for output in outputs)
    # explore shows each figure as a Plotly FigureWidget, an anywidget model holding the traces in _widget_data.
    states = notebook.metadata["widgets"]["application/vnd.jupyter.widget-state+json"]["state"].values()
    figures = [state["state"] for state in states if state["model_module"] == "anywidget" and state["state"].get("_widget_data")]
    assert figures
