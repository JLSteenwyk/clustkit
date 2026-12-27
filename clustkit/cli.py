"""Command-line interface for ClustKIT."""

from pathlib import Path
from typing import Optional

import typer

from clustkit import __version__
from clustkit.clustering_mode import (
    COVERAGE_MODES,
    DEFAULT_COVERAGE_MODE,
    DEFAULT_IDENTITY_MODE,
    DEFAULT_REPRESENTATIVE,
    HIGH_IDENTITY_MIN_COVERAGE,
    IDENTITY_MODES,
    LOW_IDENTITY_MIN_COVERAGE,
    resolve_clustering_mode,
    REFINE_MIN_COHESION,
    REFINE_MIN_COMPONENT_SIZE,
    REFINE_MIN_GAP,
    REFINE_MAX_DEPTH,
    REFINE_PEEL_MIN_COHESION,
    REFINE_PEEL_MIN_SIZE,
    REFINE_REDUNDANT_FRACTION,
    REFINE_REDUNDANT_IDENTITY,
    REFINE_REMAINDER_MODE,
    REFINE_REMAINDER_MODES,
    REPRESENTATIVE_METHODS,
)

app = typer.Typer(
    name="clustkit",
    help="Accurate protein sequence clustering via LSH, Smith-Waterman alignment, and Leiden community detection.",
    add_completion=False,
    invoke_without_command=True,
)


def version_callback(value: bool):
    if value:
        typer.echo(f"clustkit {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    input: Optional[Path] = typer.Option(
        None,
        "-i",
        "--input",
        help="Input FASTA/FASTQ file.",
        exists=True,
        readable=True,
    ),
    output: Optional[Path] = typer.Option(
        None,
        "-o",
        "--output",
        help="Output directory.",
    ),
    threshold: float = typer.Option(
        0.9,
        "-t",
        "--threshold",
        help="Sequence identity threshold (0.0-1.0).",
        min=0.0,
        max=1.0,
    ),
    alignment: str = typer.Option(
        "align",
        "--alignment",
        help="Similarity method: 'align' (default, accurate) or 'kmer' (fast).",
    ),
    clustering_mode: str = typer.Option(
        "balanced",
        "--clustering-mode",
        help="Threshold-aware preset ('balanced', 'accurate', or 'fast') controlling "
             "k-mer index candidates per sequence and the short-sequence exhaustive floor.",
    ),
    borderline_refinement: bool = typer.Option(
        False,
        "--borderline-refinement",
        help="Recover borderline pairs and confirm them with global alignment.",
    ),
    min_coverage: Optional[float] = typer.Option(
        None,
        "--min-coverage",
        help="Minimum fraction of sequence length the local alignment must "
             "span for two sequences to be linked (0 disables the check). "
             f"Default: {LOW_IDENTITY_MIN_COVERAGE} below 50% identity, "
             f"{HIGH_IDENTITY_MIN_COVERAGE} at 50% and above.",
        min=0.0,
        max=1.0,
    ),
    identity_mode: str = typer.Option(
        DEFAULT_IDENTITY_MODE,
        "--identity-mode",
        help="Identity denominator: 'shorter' divides identical residues by the "
             "shorter sequence length (CD-HIT convention, default); 'alignment' "
             "divides by alignment columns including gaps (BLAST/MMseqs2 convention).",
    ),
    coverage_mode: str = typer.Option(
        DEFAULT_COVERAGE_MODE,
        "--coverage-mode",
        help="'both' applies --min-coverage to both sequences; 'shorter' "
             "applies it only to the shorter sequence so fragments cluster "
             "with full-length sequences.",
    ),
    sketch_size: Optional[int] = typer.Option(
        None,
        "--sketch-size",
        help="Number of MinHash values per sequence for --alignment kmer. "
             "Overrides --clustering-mode.",
    ),
    kmer_size: Optional[int] = typer.Option(
        None,
        "-k",
        "--kmer-size",
        help="K-mer size for MinHash sketching in --alignment kmer mode (default: 5).",
    ),
    sensitivity: Optional[str] = typer.Option(
        None,
        "--sensitivity",
        help="LSH sensitivity for --alignment kmer: 'low', 'medium', or 'high'. "
             "Overrides --clustering-mode.",
    ),
    cluster_method: str = typer.Option(
        "auto",
        "--cluster-method",
        help="Clustering method. With the native CPU index, 'auto' uses weighted Leiden "
             "below 70%% identity and refines connected components by pair agreement at "
             "70%% and above. Without the index, 'auto' uses Leiden below 50%% and at "
             "90%% and above, with cohesion refinement in between. Explicit 'leiden', "
             "'connected', 'greedy' and 'refined' use the standard search. "
             "See run_info.json for the selected method.",
    ),
    refine_min_size: int = typer.Option(
        REFINE_MIN_COMPONENT_SIZE,
        "--refine-min-size",
        help="Components with more members than this are candidates for Leiden "
             "refinement under --cluster-method refined/auto (default: 100).",
    ),
    refine_min_cohesion: float = typer.Option(
        REFINE_MIN_COHESION,
        "--refine-min-cohesion",
        help="Keep a refinement only when the mean within-part identity exceeds "
             "the threshold by this fraction of the remaining identity range "
             "(default: 0.30; 0 disables the gate).",
    ),
    refine_min_gap: float = typer.Option(
        REFINE_MIN_GAP,
        "--refine-min-gap",
        help="Keep a refinement only when within-part identity exceeds between-part "
             "identity by at least this much (default: 0.08; 0 disables the gate).",
    ),
    refine_peel_cohesion: float = typer.Option(
        REFINE_PEEL_MIN_COHESION,
        "--refine-peel-cohesion",
        help="When a component fails the gate, still report parts whose own within-part "
             "identity exceeds the threshold by this fraction of the remaining range "
             "(default: 0.40; 0 disables peeling).",
    ),
    refine_peel_size: int = typer.Option(
        REFINE_PEEL_MIN_SIZE,
        "--refine-peel-size",
        help="Minimum members for a peeled part (default: 20).",
    ),
    refine_max_depth: int = typer.Option(
        REFINE_MAX_DEPTH,
        "--refine-max-depth",
        help="Levels of re-examination for parts larger than --refine-min-size (default: 2).",
    ),
    refine_remainder_mode: str = typer.Option(
        REFINE_REMAINDER_MODE,
        "--refine-remainder-mode",
        help="How the loose remainder of a peeled component is partitioned: 'connected', "
             "'leiden' (default) or 'star'.",
    ),
    refine_redundant_fraction: float = typer.Option(
        REFINE_REDUNDANT_FRACTION,
        "--refine-redundant-fraction",
        help="Split a component that fails the gate anyway when at least this fraction of its "
             "members has a neighbour at --refine-redundant-identity or above (default: 0.25; "
             "0 disables).",
    ),
    refine_redundant_identity: float = typer.Option(
        REFINE_REDUNDANT_IDENTITY,
        "--refine-redundant-identity",
        help="Identity that defines a near-identical neighbour for --refine-redundant-fraction "
             "(default: 0.9).",
    ),
    representative: str = typer.Option(
        DEFAULT_REPRESENTATIVE,
        "--representative",
        help="Representative selection: 'median' (member whose length is closest to the "
             "cluster median, preferring longer ties and requiring an edge to each "
             "other member under pair agreement), 'longest' (CD-HIT "
             "convention), 'centroid', or 'most_connected' (default: median).",
    ),
    device: str = typer.Option(
        "cpu",
        "--device",
        help="Device: 'cpu', 'auto', or GPU device ID (e.g., '0'). "
             "'auto' times a sample for alignment and uses the CPU for k-mer steps.",
    ),
    threads: int = typer.Option(
        1,
        "--threads",
        help="Number of CPU threads (CPU mode only).",
        min=1,
    ),
    format: str = typer.Option(
        "tsv",
        "--format",
        help="Output format: 'tsv' or 'cdhit'.",
    ),
    plot: bool = typer.Option(
        False,
        "--plot",
        help="Generate a cluster size distribution plot (requires pypubfigs).",
    ),
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        "-v",
        help="Show version and exit.",
        callback=version_callback,
        is_eager=True,
    ),
):
    """Accurate protein sequence clustering via LSH, Smith-Waterman alignment, and Leiden community detection."""
    if input is None or output is None:
        typer.echo("Error: --input (-i) and --output (-o) are required.")
        raise typer.Exit(code=1)

    from clustkit.pipeline import run_pipeline

    if kmer_size is None:
        kmer_size = 5
    try:
        sketch_size, sensitivity = resolve_clustering_mode(
            clustering_mode, threshold, sketch_size, sensitivity
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    coverage_mode = coverage_mode.lower()
    if coverage_mode not in COVERAGE_MODES:
        raise typer.BadParameter(
            f"--coverage-mode must be one of {', '.join(COVERAGE_MODES)}."
        )
    identity_mode = identity_mode.lower()
    if refine_min_size < 1:
        raise typer.BadParameter("--refine-min-size must be at least 1.")
    if not 0.0 <= refine_min_cohesion <= 1.0 or not 0.0 <= refine_min_gap <= 1.0:
        raise typer.BadParameter(
            "--refine-min-cohesion and --refine-min-gap must be between 0 and 1."
        )
    if not 0.0 <= refine_peel_cohesion <= 1.0:
        raise typer.BadParameter("--refine-peel-cohesion must be between 0 and 1.")
    if refine_peel_size < 1 or refine_max_depth < 1:
        raise typer.BadParameter("--refine-peel-size and --refine-max-depth must be at least 1.")
    if refine_remainder_mode not in REFINE_REMAINDER_MODES:
        raise typer.BadParameter(
            f"--refine-remainder-mode must be one of {', '.join(REFINE_REMAINDER_MODES)}."
        )
    if representative not in REPRESENTATIVE_METHODS:
        raise typer.BadParameter(
            f"--representative must be one of {', '.join(REPRESENTATIVE_METHODS)}."
        )
    if not 0.0 <= refine_redundant_fraction <= 1.0 or not 0.0 < refine_redundant_identity <= 1.0:
        raise typer.BadParameter(
            "--refine-redundant-fraction must be between 0 and 1 and --refine-redundant-identity in (0, 1]."
        )
    if identity_mode not in IDENTITY_MODES:
        raise typer.BadParameter(
            f"--identity-mode must be one of {', '.join(IDENTITY_MODES)}."
        )

    config = {
        "input": input,
        "output": output,
        "threshold": threshold,
        "clustering_mode": clustering_mode,
        "mode": "protein",
        "alignment": alignment,
        "alignment_threshold_scale": 0.9 if borderline_refinement else 1.0,
        "refine_global_margin": 0.1 if borderline_refinement else 0.0,
        "min_coverage": min_coverage,
        "coverage_mode": coverage_mode,
        "identity_mode": identity_mode,
        "sketch_size": sketch_size,
        "kmer_size": kmer_size,
        "sensitivity": sensitivity,
        "cluster_method": cluster_method,
        "refine_min_size": refine_min_size,
        "refine_min_cohesion": refine_min_cohesion,
        "refine_min_gap": refine_min_gap,
        "refine_peel_cohesion": refine_peel_cohesion,
        "refine_peel_size": refine_peel_size,
        "refine_max_depth": refine_max_depth,
        "refine_remainder_mode": refine_remainder_mode,
        "refine_redundant_fraction": refine_redundant_fraction,
        "refine_redundant_identity": refine_redundant_identity,
        "representative": representative,
        "device": device,
        "threads": threads,
        "format": format,
    }

    run_pipeline(config)

    if plot:
        from clustkit.plot import plot_cluster_sizes
        clusters_tsv = output / "clusters.tsv"
        if clusters_tsv.exists():
            out_path = plot_cluster_sizes(clusters_tsv, output)
            if out_path:
                typer.echo(f"Plot saved to {out_path}")
