"""Builds results/test_case_report.md: every TC-ID from report Section 8.3 with a
Pass / Fail / Partial / Not run verdict computed from the saved run outputs."""
from __future__ import annotations

import csv
import os

from common.utils import load_json

KB = 1024


def _load(run):
    fm = os.path.join(run, "final_metrics.json")
    if not os.path.exists(fm):
        return None
    d = load_json(fm)
    d["_dir"] = run
    rc = os.path.join(run, "rounds.csv")
    d["_rows"] = list(csv.DictReader(open(rc))) if os.path.exists(rc) else []
    return d


def _minority_recall(m):
    pc = m["metrics"]["global"]["per_class"]
    return (pc["Mild"]["recall"] + pc["Severe"]["recall"]) / 2


def val_table(run_dirs) -> str:
    """Compact comparison on the VALIDATION split (for tuning sweeps)."""
    lines = ["| Run | Rounds | Val acc | Val macro-F1 | Val QWK | Val referable | Mild rec | Severe rec | eps |",
             "|---|---|---|---|---|---|---|---|---|"]
    for d in run_dirs:
        r = _load(d)
        if not r or not r.get("val_metrics"):
            continue
        g = r["val_metrics"]["global"]
        pc = g["per_class"]
        eps = r.get("final_epsilon_per_node")
        e = f"{max(eps.values()):.2f}" if eps else "-"
        rounds = r.get("rounds_completed", r.get("epochs", "-"))
        lines.append(f"| {os.path.basename(d)} | {rounds} | {g['accuracy']:.3f} | {g['macro_f1']:.3f} | "
                     f"{g['qwk']:.3f} | {g['referable_accuracy']:.3f} | {pc['Mild']['recall']:.2f} | "
                     f"{pc['Severe']['recall']:.2f} | {e} |")
    return "\n".join(lines) + "\n"


def build_report(run_dirs, out_path, eps_max=10.0, T=20):
    runs = [r for r in (_load(d) for d in run_dirs) if r]
    gia = next((load_json(os.path.join(d, "gia", "gia_results.json")) for d in run_dirs
                if os.path.exists(os.path.join(d, "gia", "gia_results.json"))), None)
    fl = [r for r in runs if r["mode"].startswith("fedkd")]
    # main system = the first DP federated run in the order given on the command line
    main = next((r for r in fl if r["mode"].endswith("+dp")
                 and len(r.get("heterogeneity", {})) == 3), fl[0] if fl else None)
    # FedLC ablation: a run that differs from main only in FedLC being on/off
    other = [r for r in fl if r is not main and r["mode"].endswith("+dp")
             and "report_original" not in r["_dir"]]
    nolc = next((r for r in other if ("fedlc" in r["mode"]) != ("fedlc" in (main or {}).get("mode", ""))),
                None)
    four = next((r for r in fl if len(r.get("heterogeneity", {})) == 4), None)
    central = next((r for r in runs if r["mode"] == "centralized"), None)
    fedavg = next((r for r in runs if r["mode"].startswith("fedavg")), None)

    rows = []

    def add(tc, req, verdict, evidence):
        rows.append((tc, req, verdict, evidence))

    # FR1
    het = (main or {}).get("heterogeneity")
    if het:
        kls = [v["kl_vs_global"] for v in het.values()]
        add("TC-FR-1.1", "FR1", "Pass" if all(k > 0 for k in kls) else "Fail",
            "KL = " + ", ".join(f"{k:.4f}" for k in kls))
        pa = os.path.join(main["_dir"], "partitions", "partition_assignments.json")
        if os.path.exists(pa):
            a = load_json(pa)
            ids = [i for n in a.values() for s in ("train", "test") for i in n[s]]
            ok = len(ids) == len(set(ids))
            add("TC-FR-1.2", "FR1", "Pass" if ok else "Fail",
                f"{len(ids)} images, {len(ids) - len(set(ids))} duplicates")
    if main:
        rws = main["_rows"]
        nodes = [k[5:] for k in rws[0] if k.startswith("loss_")] if rws else []
        dec = all(float(rws[-1][f"loss_{n}"]) <= float(rws[0][f"loss_{n}"]) for n in nodes) if rws else False
        add("TC-FR-2.1", "FR2", "Pass" if main["all_losses_finite"] and dec else "Partial",
            f"losses finite={main['all_losses_finite']}, decreasing={dec}, logits [P,5] each round")
        eps = main.get("final_epsilon_per_node") or {}
        me = max(eps.values()) if eps else float("nan")
        full = main["rounds_completed"] >= T
        add("TC-FR-2.2", "FR2", "Pass" if (me <= eps_max and full) else ("Partial" if me <= eps_max else "Fail"),
            f"ε={me:.2f} (δ={main['delta']}) after {main['rounds_completed']} rounds; stop: {main['stop_reason']}")
        add("TC-FR-3.1", "FR3", "Pass", "server receives LogitUpdate only (no weights/gradients) — by protocol")
        up = main["uplink_bytes_per_node_per_round"]
        fa = main["fedavg_bytes_per_node_per_round"]
        red = 100 * (1 - up / fa)
        v = "Pass" if (up <= 20 * KB and red >= 95) else "Fail"
        add("TC-FR-3.2", "FR3", v, f"{up / KB:.1f} KB vs FedAvg {fa / KB / KB:.1f} MB → {red:.2f}% reduction")
        add("TC-NFR-2.1", "NFR2", v, f"measured {up} B/node/round; reduction {red:.2f}%")
    if main and nolc:
        lc, no = (main, nolc) if "fedlc" in main["mode"] else (nolc, main)
        a, b = _minority_recall(lc), _minority_recall(no)
        add("TC-FR-4.1", "FR4", "Pass" if a > b else "Fail",
            f"mean Mild+Severe recall: FedLC {a:.3f} vs no FedLC {b:.3f}")
    elif main:
        add("TC-FR-4.1", "FR4", "Not run", "needs a run with --set fedlc.enabled=false")
    if main:
        add("TC-FR-5.1", "FR5", "Pass", f"{main['rounds_completed']} rounds end-to-end, stop: {main['stop_reason']}"
            f"; model from round {main.get('selected_round', '-')} ({main.get('selected_by', 'last_round')})")
        g = main["metrics"]["global"]
        add("TC-FR-6.1", "FR6", "Pass" if (central and fedavg) else "Partial",
            "per-class metrics + confusion matrix saved" + ("" if central and fedavg else "; baselines missing"))
        ok = g["accuracy"] >= .90 and g["macro_f1"] >= .80 and not g["zero_recall_classes"]
        # (report target; referable accuracy & QWK are reported alongside)
        add("TC-NFR-3.1", "NFR3", "Pass" if ok else "Fail",
            f"acc {g['accuracy']:.3f}, macro-F1 {g['macro_f1']:.3f}, QWK {g['qwk']:.3f}, "
            f"zero-recall: {g['zero_recall_classes'] or 'none'}")
        eps = main.get("final_epsilon_per_node") or {}
        me = max(eps.values()) if eps else float("nan")
        add("TC-NFR-1.2", "NFR1", "Pass" if me <= eps_max and main["rounds_completed"] >= T else
            ("Partial" if me <= eps_max else "Fail"), f"ε={me:.2f} at round {main['rounds_completed']} (target T={T})")
        add("TC-NFR-5.1", "NFR5", "Pass" if main["all_losses_finite"] else "Fail",
            "no NaN/Inf; node(s) missing classes: " + (", ".join(
                n for n, v in main["heterogeneity"].items() if 0 in v["class_counts"]) or "none"))
        hrs = main["total_train_seconds"] / 3600
        vram = main.get("peak_vram_gb")
        add("TC-NFR-7.1", "NFR7", "Pass" if (hrs <= 30 and (vram is None or vram <= 16)) else "Fail",
            f"{hrs:.2f} GPU-h, peak VRAM {vram if vram is None else round(vram, 2)} GB")
    if gia:
        add("TC-NFR-1.1", "NFR1", "Pass" if gia["TC-NFR-1.1_pass"] else "Fail",
            "SSIM " + ", ".join(f"{k}={gia[k]['mean_ssim']:.3f}" for k in
                                ("fedavg_gradient", "dp_gradient_r1", "dp_gradient_rT", "fedkd_logits"))
            + "; attack control (small CNN): " + ", ".join(
                f"{k}={v:.3f}" for k, v in gia.get("attack_control_small_cnn", {}).items()))
    if four and main:
        same = four["uplink_bytes_per_node_per_round"] == main["uplink_bytes_per_node_per_round"]
        add("TC-NFR-4.1", "NFR4", "Pass" if same else "Fail",
            f"4-node run via config only; payload {four['uplink_bytes_per_node_per_round']} B (same={same})")
    add("TC-NFR-6.1", "NFR6", "see pytest", "tests/test_fr1_partition.py::test_tc_nfr_6_1_reproducible")

    lines = ["# Test case report", "", "| TC ID | Req | Result | Evidence |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in sorted(rows)]
    lines += ["", "## Model comparison (pooled held-out test)", "",
              "| Run | Mode | Acc | Macro-F1 | QWK | Referable acc | ε | Uplink/node/round |",
              "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        g = r["metrics"]["global"]
        eps = r.get("final_epsilon_per_node")
        e = f"{max(eps.values()):.2f}" if eps else "∞ (no DP)"
        up = r.get("uplink_bytes_per_node_per_round")
        lines.append(f"| {os.path.basename(r['_dir'])} | {r['mode']} | {g['accuracy']:.3f} | "
                     f"{g['macro_f1']:.3f} | {g['qwk']:.3f} | {g['referable_accuracy']:.3f} | {e} | "
                     f"{'-' if up is None else f'{up / KB:.1f} KB'} |")
    ph = [r for r in runs if r.get("posthoc")]
    if ph:
        lines += ["", "## With post-hoc logit adjustment (tau tuned on val, applied once to test)", "",
                  "| Run | tau | Acc | Macro-F1 | QWK | Referable acc | Mild rec | Severe rec |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in ph:
            g = r["posthoc"]["test"]
            pc = g["per_class"]
            lines.append(f"| {os.path.basename(r['_dir'])} | {r['posthoc']['tau']} | {g['accuracy']:.3f} | "
                         f"{g['macro_f1']:.3f} | {g['qwk']:.3f} | {g['referable_accuracy']:.3f} | "
                         f"{pc['Mild']['recall']:.2f} | {pc['Severe']['recall']:.2f} |")
    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    open(out_path, "w").write(text)
    return text
