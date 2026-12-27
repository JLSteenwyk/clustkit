"""Check the plotted cluster counts and cumulative sequence percentages."""

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.figure import Figure
from typer.testing import CliRunner

from clustkit.cli import app
from clustkit.plot import plot_cluster_sizes


@pytest.mark.parametrize("labels,coverage", [
    ([1, 5, 9], [100]),
    ([8, 3, 8, 5, 8, 3], [100, 500 / 6, 50]),
    ([2, 2], [100, 100]),
])
def test_plot_data_and_png(tmp_path, monkeypatch, labels, coverage):
    path = tmp_path / "clusters.tsv"
    path.write_text("sequence_id\tcluster_id\tis_representative\n" + "".join(
        f"p{i}\t{label}\tFalse\n" for i, label in enumerate(labels)
    ))
    save = Figure.savefig

    def check_and_save(fig, *args, **kwargs):
        histogram, cumulative = fig.axes
        assert sum(bar.get_height() for bar in histogram.patches) == len(set(labels))
        assert histogram.get_xscale() == cumulative.get_xscale() == "log"
        curve = cumulative.lines[0]
        np.testing.assert_array_equal(curve.get_xdata(), np.arange(1, len(coverage) + 1))
        np.testing.assert_allclose(curve.get_ydata(), coverage)
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", check_and_save)
    with mpl.rc_context():
        output = plot_cluster_sizes(path, tmp_path / "plots")
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_header_only_produces_no_plot(tmp_path):
    path = tmp_path / "empty.tsv"
    path.write_text("sequence_id\tcluster_id\tis_representative\n")
    with mpl.rc_context():
        assert plot_cluster_sizes(path, tmp_path) is None
    assert not list(tmp_path.glob("*.png"))


def test_cli_plot(tmp_path, synthetic_fasta_path):
    with mpl.rc_context():
        result = CliRunner().invoke(app, [
            "-i", str(synthetic_fasta_path), "-o", str(tmp_path), "--threads", "1", "--plot"
        ])
    assert result.exit_code == 0, result.exception
    output = tmp_path / "cluster_size_distribution.png"
    assert output.is_file()
    assert str(output) in result.output
