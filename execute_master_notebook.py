#!/usr/bin/env python3
"""Execute code cells of PharmaGNN_DDI_Master_Pipeline.ipynb and embed rich outputs.

Captures:
  - stdout text streams
  - Matplotlib plots as base64 PNG images
  - Pandas DataFrame representations
"""
import base64
import io
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run_notebook(nb_path):
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Globals dict shared across cells
    exec_globals = {}
    
    # Custom display function
    pending_outputs = []
    
    def custom_display(obj):
        if hasattr(obj, 'to_html'):
            html = obj.to_html()
            text = str(obj)
            pending_outputs.append({
                "output_type": "display_data",
                "data": {
                    "text/html": html,
                    "text/plain": text
                },
                "metadata": {}
            })
        else:
            pending_outputs.append({
                "output_type": "display_data",
                "data": {
                    "text/plain": str(obj)
                },
                "metadata": {}
            })

    exec_globals['display'] = custom_display

    exec_count = 1
    for cell_idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue

        code_lines = cell["source"]
        if isinstance(code_lines, list):
            code_text = "".join(code_lines)
        else:
            code_text = code_lines

        # Skip bash lines like !pip
        executable_lines = []
        for line in code_text.splitlines():
            if line.strip().startswith("!") or line.strip().startswith("%"):
                continue
            executable_lines.append(line)
        
        exec_code = "\n".join(executable_lines).strip()
        if not exec_code:
            cell["outputs"] = []
            cell["execution_count"] = None
            continue

        print(f"Executing Code Cell {cell_idx}...")
        pending_outputs.clear()

        # Intercept stdout
        old_stdout = sys.stdout
        stdout_buf = io.StringIO()
        sys.stdout = stdout_buf

        # Clear any existing matplotlib figures
        plt.close('all')

        try:
            exec(exec_code, exec_globals)
        except Exception as e:
            print(f"Error executing cell {cell_idx}: {e}")
            raise
        finally:
            sys.stdout = old_stdout

        out_text = stdout_buf.getvalue()
        cell_outputs = []

        # 1. Any pending display items (DataFrames)
        for d in pending_outputs:
            cell_outputs.append(d)

        # 2. Captured Matplotlib figures
        fig_nums = plt.get_fignums()
        if fig_nums:
            for fnum in fig_nums:
                fig = plt.figure(fnum)
                img_buf = io.BytesIO()
                fig.savefig(img_buf, format='png', bbox_inches='tight', dpi=130)
                img_buf.seek(0)
                b64_png = base64.b64encode(img_buf.read()).decode('utf-8')
                cell_outputs.append({
                    "output_type": "display_data",
                    "data": {
                        "image/png": b64_png,
                        "text/plain": "<Figure size ...>"
                    },
                    "metadata": {}
                })
            plt.close('all')

        # 3. Captured stdout
        if out_text:
            cell_outputs.append({
                "output_type": "stream",
                "name": "stdout",
                "text": out_text.splitlines(keepends=True)
            })

        cell["outputs"] = cell_outputs
        cell["execution_count"] = exec_count
        exec_count += 1

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    print(f"🎉 Sukses: Seluruh sel pada {nb_path} telah dieksekusi dan outputnya ter-embed!")

if __name__ == "__main__":
    run_notebook("/Users/kennyvws/projects/molecular-gnn-ddi/PharmaGNN_DDI_Master_Pipeline.ipynb")
