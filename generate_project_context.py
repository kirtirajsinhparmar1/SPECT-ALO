import os
import datetime
import glob

# --- CONFIGURATION ---
PROJECT_ROOT = "/vscratch/grp-rutaoyao/Kirtiraj/ALO"
OUTPUT_FILE = "CONTEXT_FOR_NEXT_CHAT.txt"

# Files to EXCLUDE from the dump (to keep it clean)
EXCLUDE_FILES = [
    "generate_project_context.py",  # Don't dump this script itself
    "__init__.py"
]

def read_file_content(filepath):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"[Error reading file: {e}]"

def main():
    print(f"--- Generating Smart Context Report for: {PROJECT_ROOT} ---")
    
    # 1. Auto-Discover all Code Files (.py and .sh)
    # We look for all .py and .sh files in the root folder
    all_files = glob.glob(os.path.join(PROJECT_ROOT, "*.py")) + \
                glob.glob(os.path.join(PROJECT_ROOT, "*.sh"))
    
    all_files.sort() # Sort alphabetically so 1_ comes before 10_
    
    report = []
    
    # --- HEADER ---
    report.append(f"# PROJECT CONTEXT SNAPSHOT")
    report.append(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Location: `{PROJECT_ROOT}`")
    report.append("\n## Project Description")
    report.append("This project is a Bayesian Optimization pipeline for a Multi-Pinhole SPECT scanner.")
    report.append("It includes geometry generation, physics ray-tracing (PPDF), MLEM reconstruction, and metric evaluation (JI/CNR).")

    # --- FILE DUMP ---
    report.append(f"\n## Source Code ({len(all_files)} files detected)")
    
    for full_path in all_files:
        filename = os.path.basename(full_path)
        
        # Skip excluded files
        if filename in EXCLUDE_FILES:
            continue
            
        print(f"  -> Including: {filename}")
        
        content = read_file_content(full_path)
        
        report.append(f"\n### FILE: `{filename}`")
        report.append("```python" if filename.endswith(".py") else "```bash")
        report.append(content)
        report.append("```")
        report.append("---")

    # --- DIRECTORY TREE ---
    report.append("\n## Full Directory Structure")
    report.append("```text")
    for root, dirs, files in os.walk(PROJECT_ROOT):
        level = root.replace(PROJECT_ROOT, '').count(os.sep)
        indent = ' ' * 4 * (level)
        report.append(f"{indent}📁 {os.path.basename(root)}/")
        subindent = ' ' * 4 * (level + 1)
        for f in files:
            report.append(f"{subindent}📄 {f}")
    report.append("```")

    # --- SAVE ---
    output_path = os.path.join(PROJECT_ROOT, OUTPUT_FILE)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print(f"\n✅ Done! Context saved to: {output_path}")
    print("Whenever you change code or add files, just run this script again to update the report.")

if __name__ == "__main__":
    main()