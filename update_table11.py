#!/usr/bin/env python3
"""
Update Table 11 in main.tex with new Strategy C and D data for RU/TH/KO.
"""

import re
import json
from pathlib import Path

def load_results(json_path: str = "strategy_cd_results.json"):
    """Load experiment results."""
    with open(json_path) as f:
        return json.load(f)

def update_table11(tex_path: str = "main.tex", results: dict = None):
    """Update Table 11 with new results."""

    if results is None:
        results = load_results()

    # Extract accuracies
    ru_c = results["RU_C"]["accuracy"]
    ru_d = results["RU_D"]["accuracy"]
    th_c = results["TH_C"]["accuracy"]
    th_d = results["TH_D"]["accuracy"]
    ko_c = results["KO_C"]["accuracy"]
    ko_d = results["KO_D"]["accuracy"]

    # Read main.tex
    with open(tex_path) as f:
        content = f.read()

    # Find and replace the table rows
    # RU row
    old_ru = r"RU & T1 & 70\.8 & \textbf\{76\.8\} & & \\\\"
    new_ru = f"RU & T1 & 70.8 & \\textbf{{76.8}} & {ru_c:.1f} & {ru_d:.1f} \\\\"

    # TH row
    old_th = r"TH & T2 & 58\.8 & \textbf\{76\.8\} & & &?\\\\"
    new_th = f"TH & T2 & 58.8 & \\textbf{{76.8}} & {th_c:.1f} & {th_d:.1f} \\\\"

    # KO row
    old_ko = r"KO & T2 & 61\.6 & \textbf\{76\.8\} & & &?\\\\"
    new_ko = f"KO & T2 & 61.6 & \\textbf{{76.8}} & {ko_c:.1f} & {ko_d:.1f} \\\\"

    # Apply replacements
    content = re.sub(old_ru, new_ru, content)
    content = re.sub(old_th, new_th, content)
    content = re.sub(old_ko, new_ko, content)

    # Update caption
    old_caption = r"Strategies C and D tested on subset of languages \(see text\)\."
    new_caption = "Strategies C and D tested on all languages."
    content = content.replace(old_caption, new_caption)

    # Backup original
    backup_path = tex_path + ".backup"
    with open(backup_path, "w") as f:
        with open(tex_path) as orig:
            f.write(orig.read())

    # Write updated version
    with open(tex_path, "w") as f:
        f.write(content)

    print("✅ Table 11 updated successfully!")
    print(f"\nNew values:")
    print(f"  RU: C={ru_c:.1f}%, D={ru_d:.1f}%")
    print(f"  TH: C={th_c:.1f}%, D={th_d:.1f}%")
    print(f"  KO: C={ko_c:.1f}%, D={ko_d:.1f}%")
    print(f"\nBackup saved to: {backup_path}")

    # Generate LaTeX table snippet
    print(f"\nUpdated table rows:")
    print(f"RU & T1 & 70.8 & \\textbf{{76.8}} & {ru_c:.1f} & {ru_d:.1f} \\\\")
    print(f"BN & T2 & 54.8 & \\textbf{{76.8}} & 53.6 & 53.2 \\\\")
    print(f"TH & T2 & 58.8 & \\textbf{{76.8}} & {th_c:.1f} & {th_d:.1f} \\\\")
    print(f"KO & T2 & 61.6 & \\textbf{{76.8}} & {ko_c:.1f} & {ko_d:.1f} \\\\")

if __name__ == "__main__":
    try:
        update_table11()
    except FileNotFoundError:
        print("⚠️  strategy_cd_results.json not found. Experiment may still be running.")
        print("   Run this script after the experiment completes.")
    except Exception as e:
        print(f"❌ Error: {e}")
