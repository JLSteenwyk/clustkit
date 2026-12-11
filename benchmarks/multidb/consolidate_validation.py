"""Consolidate validation outputs into a machine-readable summary and report."""

import json
from pathlib import Path

import os

ROOT = Path(os.environ.get(
    "CLUSTKIT_VALIDATION_ROOT",
    Path(__file__).resolve().parent / "final_validation",
))
METHODS = ("clustkit", "cd-hit", "linclust", "mmseqs2")
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
GENERIC_SUITES = {
    "Biological family recovery": {
        "Pfam G": ("pfam_final_g", "metrics_family.json"),
        "Pfam H": ("pfam_final_h", "metrics_family.json"),
        "SCOPe family": ("scope", "metrics_family.json"),
        "SCOPe superfamily": ("scope", "metrics_superfamily.json"),
        "TIGRFAM": (None, None),
    },
    "Multi-domain architecture recovery": {
        "SCOP multi-domain": ("multidomain", "metrics_multidomain.json"),
    },
    "Full-length architecture recovery": {
        "Swiss-Prot Pfam architecture": ("swissprot", "metrics_pfam_architecture.json"),
    },
    "Threshold fidelity": {
        "Exhaustive alignment reference": ("threshold", "metrics_threshold.json"),
    },
}


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def metric_values(metrics, threshold_kind=False):
    if threshold_kind:
        return {
            "precision": metrics["within_cluster_precision"],
            "recall": metrics["eligible_pair_recall"],
            "f1": metrics["threshold_f1"],
            "macro_f1": None,
            "ari": None,
        }
    return {
        "precision": metrics["pairwise_precision"],
        "recall": metrics["pairwise_recall"],
        "f1": metrics["pairwise_f1"],
        "macro_f1": metrics["family_macro_f1"],
        "ari": metrics["family_ari"],
    }


def collect_suite(prefix, filename):
    records = []
    for threshold in THRESHOLDS:
        for method in METHODS:
            path = ROOT / f"{prefix}_candidate" / method / str(threshold) / filename
            metrics = read_json(path)
            if metrics is None:
                if method == "cd-hit" and threshold == 0.3:
                    status = "not_applicable"
                else:
                    status = "pending"
                records.append({
                    "method": method, "threshold": threshold, "status": status
                })
                continue
            record = {
                "method": method,
                "threshold": threshold,
                "status": "completed",
                "num_sequences": metrics["num_sequences"],
                "num_clusters": metrics["num_clusters"],
                **metric_values(metrics, prefix == "threshold"),
            }
            if method == "clustkit":
                baseline = read_json(
                    ROOT / f"{prefix}_baseline" / method / str(threshold) / filename
                )
                if baseline:
                    baseline_values = metric_values(baseline, prefix == "threshold")
                    record["baseline"] = baseline_values
                    record["candidate_minus_baseline"] = {
                        key: record[key] - value
                        for key, value in baseline_values.items()
                        if value is not None
                    }
            records.append(record)
    return records


def collect_tigrfam():
    candidate = read_json(ROOT / "tigrfam_candidate" / "summary.json")
    baseline = read_json(ROOT / "tigrfam_baseline" / "summary.json")
    if candidate is None:
        return {"status": "pending"}
    results = {}
    complete = True
    for method in METHODS:
        for threshold in THRESHOLDS:
            key = f"{method}/{threshold}"
            result = candidate["results"].get(key)
            if result is None:
                results[key] = {"status": "pending"}
                complete = False
                continue
            if result["status"] == "not_applicable":
                results[key] = {"status": "not_applicable"}
                continue
            if result["status"] != "completed" or result.get("num_families") != 40:
                results[key] = {"status": "pending"}
                complete = False
                continue
            record = {"status": "completed", "num_families": 40}
            for label in ("tax_class", "tax_family", "tax_genus"):
                record[label] = {
                    metric: result["metrics"][label][metric]
                    for metric in ("family_ami", "family_nmi", "family_macro_f1")
                }
            if method == "clustkit" and baseline:
                baseline_result = baseline["results"].get(key)
                if baseline_result and baseline_result["status"] == "completed":
                    record["baseline"] = {
                        label: baseline_result["metrics"][label]["family_ami"]["mean"]
                        for label in ("tax_class", "tax_family", "tax_genus")
                    }
            results[key] = record
    return {"status": "completed" if complete else "pending", "results": results}


def collect_annotation_consistency():
    records = []
    for threshold in THRESHOLDS:
        for method in METHODS:
            metrics = read_json(
                ROOT / "swissprot_candidate" / method / str(threshold) /
                "metrics_annotations.json"
            )
            if metrics is None:
                status = "not_applicable" if method == "cd-hit" and threshold == 0.3 else "pending"
                records.append({"method": method, "threshold": threshold, "status": status})
                continue
            records.append({
                "method": method,
                "threshold": threshold,
                "status": "completed",
                "pfam_exact": metrics["pfam_exact"],
                "pfam_jaccard": metrics["pfam_jaccard"],
                "go_all": metrics["go_all_jaccard"],
                "go_experimental": metrics["go_experimental_jaccard"],
                "excluded_empty_experimental": metrics[
                    "excluded_empty_experimental_comparisons"
                ],
            })
    return records


def format_number(value):
    if value is None:
        return "—"
    if value and abs(value) < 0.0001:
        return f"{value:.2e}"
    return f"{value:.4f}"


def render_generic_table(records, threshold_kind=False):
    lines = [
        "| Threshold | Method | Precision | Recall | F1 | Macro F1 | ARI | Δ macro F1 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for record in records:
        if record["status"] != "completed":
            continue
        delta = record.get("candidate_minus_baseline", {}).get("macro_f1")
        lines.append(
            f"| {record['threshold']} | {record['method']} | "
            f"{format_number(record['precision'])} | {format_number(record['recall'])} | "
            f"{format_number(record['f1'])} | {format_number(record['macro_f1'])} | "
            f"{format_number(record['ari'])} | {format_number(delta)} |"
        )
    return lines


def main():
    summary = {"categories": {}, "pending": []}
    lines = [
        "# ClustKIT multi-database accuracy report",
        "",
        "All comparisons use identical input sequences and complete-assignment validation.",
        "Scores are limited to the documented datasets and configurations; they are not a universal ranking.",
        "",
    ]
    for category, suites in GENERIC_SUITES.items():
        lines.extend([f"## {category}", ""])
        summary["categories"][category] = {}
        for name, (prefix, filename) in suites.items():
            if prefix is None:
                tigrfam = collect_tigrfam()
                summary["categories"][category][name] = tigrfam
                lines.extend([f"### {name}", ""])
                if tigrfam["status"] == "pending":
                    lines.extend(["Pending.", ""])
                    summary["pending"].append(name)
                else:
                    lines.extend([
                        "| Threshold | Method | Rank | AMI | NMI | Macro F1 |",
                        "|---:|---|---|---:|---:|---:|",
                    ])
                    for key, result in tigrfam["results"].items():
                        if result["status"] != "completed":
                            continue
                        method, threshold = key.split("/")
                        for rank in ("tax_class", "tax_family", "tax_genus"):
                            lines.append(
                                f"| {threshold} | {method} | {rank} | "
                                f"{format_number(result[rank]['family_ami']['mean'])} | "
                                f"{format_number(result[rank]['family_nmi']['mean'])} | "
                                f"{format_number(result[rank]['family_macro_f1']['mean'])} |"
                            )
                    lines.append("")
                continue
            records = collect_suite(prefix, filename)
            summary["categories"][category][name] = records
            pending = [r for r in records if r["status"] == "pending"]
            if pending:
                summary["pending"].extend(f"{name} {r['method']} {r['threshold']}" for r in pending)
            lines.extend([f"### {name}", ""])
            lines.extend(render_generic_table(records, prefix == "threshold"))
            lines.append("")

    annotation_records = collect_annotation_consistency()
    summary["categories"]["Annotation consistency"] = {
        "Swiss-Prot representative-to-member": annotation_records
    }
    lines.extend([
        "## Annotation consistency", "",
        "Scores are means of per-cluster representative-to-member means. "
        "Experimental GO excludes empty-empty comparisons.", "",
        "| Threshold | Method | Pfam exact | Pfam Jaccard | GO all | GO experimental | Experimental pairs |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for record in annotation_records:
        if record["status"] != "completed":
            continue
        lines.append(
            f"| {record['threshold']} | {record['method']} | "
            f"{format_number(record['pfam_exact']['mean_of_cluster_means'])} | "
            f"{format_number(record['pfam_jaccard']['mean_of_cluster_means'])} | "
            f"{format_number(record['go_all']['mean_of_cluster_means'])} | "
            f"{format_number(record['go_experimental']['mean_of_cluster_means'])} | "
            f"{record['go_experimental']['num_comparisons']} |"
        )
    for record in annotation_records:
        if record["status"] == "pending":
            summary["pending"].append(
                f"Annotation consistency {record['method']} {record['threshold']}"
            )
    lines.append("")

    promotion = read_json(ROOT / "full_matrix_promotion_audit.json")
    if promotion is None:
        promotion = read_json(ROOT / "high_identity_promotion_audit.json")
    competitor_summary = read_json(ROOT / "high_identity_competitor_summary.json")
    summary["high_identity_competitors"] = competitor_summary
    if competitor_summary:
        lines.extend([
            "## High-identity competitor summary", "",
            "Mean macro F1 across six heterogeneous cells is descriptive; per-cell tables and paired intervals govern interpretation.", "",
            "| Method | Mean macro F1 across six cells |",
            "|---|---:|",
        ])
        for method, values in competitor_summary["cross_dataset"].items():
            lines.append(
                f"| {method} | {format_number(values['mean_macro_f1_across_six_cells'])} |"
            )
        lines.extend(["", "Differences with paired 95% intervals excluding zero:", ""])
        for cell, values in competitor_summary["cells"].items():
            for method, comparison in values["comparisons"].items():
                ci = comparison["paired_family_bootstrap"]["ci95"]
                if ci[0] > 0:
                    lines.append(f"- {cell}: ClustKIT higher than {method}.")
                elif ci[1] < 0:
                    lines.append(f"- {cell}: ClustKIT lower than {method}.")
        lines.append("")

    tigrfam_high = read_json(ROOT / "tigrfam_high_paired.json")
    summary["tigrfam_high_identity"] = tigrfam_high
    if tigrfam_high:
        lines.extend([
            "### TIGRFAM 40-family 0.9 AMI", "",
            "| Rank | Baseline | ClustKIT | Comparison | Delta | Paired 95% CI |",
            "|---|---:|---:|---|---:|---|",
        ])
        for rank, values in tigrfam_high.items():
            for method, comparison in values["comparisons"].items():
                lines.append(
                    f"| {rank} | {format_number(values['baseline_mean'])} | "
                    f"{format_number(values['candidate_mean'])} | ClustKIT − {method} | "
                    f"{format_number(comparison['delta'])} | "
                    f"[{comparison['ci95'][0]:.4f}, {comparison['ci95'][1]:.4f}] |"
                )
        lines.append("")

    summary["promotion_audit"] = promotion
    lines.extend(["## Candidate promotion audit", ""])
    if promotion is None:
        lines.extend(["Pending.", ""])
    else:
        lines.extend([
            f"- Mean family-F1 delta: {promotion['mean_family_f1_delta']:.6f}",
            f"- Family-bootstrap 95% CI: [{promotion['family_bootstrap_ci95'][0]:.6f}, {promotion['family_bootstrap_ci95'][1]:.6f}]",
            f"- Mean pairwise-precision delta: {promotion['mean_pairwise_precision_delta']:.6f}",
            f"- Worst cell macro-F1 delta: {promotion['worst_cell_macro_f1_delta']:.6f}",
            f"- Promotion guardrails passed: {promotion['promotion_pass']}",
            "",
        ])

    limitations_path = ROOT / "limitations.md"
    if limitations_path.exists():
        lines.extend(["## Dataset scope and limitations", "", limitations_path.read_text().strip(), ""])
    else:
      lines.extend([
        "## Dataset scope and limitations", "",
        "| Dataset | Validation size | Selection and caveat |",
          "|---|---:|---|",
          "| Pfam G | 2,429 sequences | Existing held-out seed-family set; high thresholds are near-singleton regimes |",
          "| Pfam H | 1,776 sequences | Existing held-out seed-family set; high thresholds are near-singleton regimes |",
          "| SCOPe/ASTRAL | 13,265 domains | Stable 2.08 ASTRAL <95% SEQRES subset; disjoint superfamilies; at most 200 per family |",
          "| TIGRFAM | 80,000 sequences | 40 hash-selected families, 2,000 per family; taxonomy is a proxy within homologous families |",
          "| Multi-domain | 1,800 constructs | 90 architectures and 20 replicates; controlled two-domain concatenations |",
          "| Swiss-Prot | 4,811 proteins | 757 complete Pfam architectures; at most 20 per architecture |",
          "| Threshold fidelity | 180 sequences | 60 empirical backbones plus controlled 92%/85% substitution variants; 16,110 exhaustive pairs |",
          "",
          "CD-HIT 0.3 is N/A. Equal nominal thresholds do not guarantee identical identity or linkage semantics. "
          "Coverage sensitivity uses 80% symmetric coverage for CD-HIT and MMseqs2/Linclust; ClustKIT retains its native local-SW acceptance rule. "
          "Family labels at high identity describe biological granularity, not threshold correctness; threshold-fidelity results are reported separately. "
          "At SCOPe 0.3, baseline and candidate generated identical 21,964,716 candidates and 64,952 graph edges; stochastic Leiden partitions changed macro F1 by only -0.00160 (family) and -0.00178 (superfamily), within the 0.01 regression guardrail.",
          "",
          "The frozen baseline and candidate source manifests, exact commands, assignment checksums, and tool versions are preserved in the run directories. "
          "Results support claims only for these empirical and controlled datasets, not a universal accuracy ranking.",
          "",
      ])

    lines.extend(["## Completion", ""])
    if summary["pending"]:
        lines.append(f"Pending cells: {len(summary['pending'])}.")
        lines.extend(f"- {item}" for item in summary["pending"])
    else:
        lines.append("All configured cells are complete or explicitly N/A.")
    lines.append("")
    summary["complete"] = not summary["pending"]
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (ROOT / "report.md").write_text("\n".join(lines))
    print(json.dumps({"complete": summary["complete"], "pending_cells": len(summary["pending"])}))


if __name__ == "__main__":
    main()
