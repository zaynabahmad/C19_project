"""Build the comparison table (blurred input vs Wiener vs trained model(s)) from the saved result files.

    python3 -m src.compare

Reads results/tables/wiener_summary.json and every results/tables/eval_*_test.json.
Writes results/tables/comparison.md and results/tables/comparison.tex.
It only COPIES measured numbers; it also checks that every method was evaluated on the same test images.
"""
import glob
import json
from pathlib import Path

TABLES = Path("results/tables")


def main():
    wiener = json.load(open(TABLES / "wiener_summary.json"))["gopro_test"]
    models = [json.load(open(f)) for f in sorted(glob.glob(str(TABLES / "eval_*_test.json")))]
    models = [m for m in models if not m.get("limit")]  # drop quick tests made with --limit
    rows = [("Blurred input (no processing)", "-", wiener["mean_psnr_blurred"], wiener["mean_ssim_blurred"]),
            ("Wiener filter (1 assumed kernel + K)", "-", wiener["mean_psnr_wiener"], wiener["mean_ssim_wiener"])]
    for m in models:
        tile = f", tiles {m['tile']}" if m["tile"] else ""
        rows.append((f"Compact Transformer '{m['model']}' ({m['trained_epochs']} epochs{tile})",
                     f"{m['parameters']:,}", m["mean_psnr_model"], m["mean_ssim_model"]))
        if m["n"] != wiener["n_test"]:
            print(f"WARNING: {m['tag']} was evaluated on {m['n']} pairs, Wiener on {wiener['n_test']}.")
        if abs(m["mean_psnr_blurred"] - wiener["mean_psnr_blurred"]) > 1e-6:
            print(f"WARNING: blurred-input PSNR of {m['tag']} differs from the Wiener run: the test images or "
                  f"metric settings are not identical.")
        else:
            print(f"check OK: {m['tag']} and Wiener used identical test images and metrics.")

    md = ["| Method | Parameters | PSNR (dB) | SSIM |", "|---|---|---|---|"]
    md += [f"| {n} | {p} | {psnr:.2f} | {ssim:.3f} |" for n, p, psnr, ssim in rows]
    (TABLES / "comparison.md").write_text("\n".join(md) + "\n")

    tex = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule", "Method & Parameters & PSNR (dB) & SSIM \\\\", "\\midrule"]
    tex += [f"{n.replace('_', ' ')} & {p} & {psnr:.2f} & {ssim:.3f} \\\\" for n, p, psnr, ssim in rows]
    tex += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "comparison.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
