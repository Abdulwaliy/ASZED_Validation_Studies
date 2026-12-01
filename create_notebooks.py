import json
import re
import os

def py_to_ipynb(py_filepath, ipynb_filepath):
    print(f"Converting {py_filepath} to {ipynb_filepath}")
    with open(py_filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Split the file by section headers
    # A section header looks like # ---------- SOMETHING ---------- or # ========== SOMETHING ==========
    # We will use regex to find these and split the content
    
    sections = re.split(r'(?m)^(?:#\s*[-=]{10,}\s*.*?\s*[-=]{10,}\s*)$', content)
    headers = re.findall(r'(?m)^(#\s*[-=]{10,}\s*.*?\s*[-=]{10,}\s*)$', content)
    
    cells = []
    
    # Add a markdown cell at the top describing the notebook
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            f"# {os.path.basename(py_filepath)} converted to Notebook\n",
            "This notebook was automatically generated from the corresponding python script.\n",
            "You can run the cells sequentially."
        ]
    })
    
    # First section (usually imports and module docstring) before any header
    if sections[0].strip():
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + '\n' for line in sections[0].strip('\n').split('\n')]
        })
    
    # Following sections with their headers
    for i in range(len(headers)):
        header = headers[i]
        body = sections[i+1].strip('\n')
        
        # Add a markdown cell for the header
        clean_header_text = header.strip('# =-.')
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [f"### {clean_header_text}"]
        })
        
        # Add the code cell
        if body:
            cells.append({
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + '\n' for line in (header + '\n' + body).split('\n')]
            })
            
    # Fix the last line of each code source to not have a trailing newline if not needed, 
    # but the jupyter format expects \n at the end of each line except maybe the last.
    # The list comprehension above adds \n to every line. We strip the last \n for correctness.
    for cell in cells:
        if cell["cell_type"] == "code" and cell["source"]:
            if cell["source"][-1].endswith('\n'):
                cell["source"][-1] = cell["source"][-1][:-1]
                
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.8"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    with open(ipynb_filepath, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1)

if __name__ == "__main__":
    base_dir = r"c:\Users\admin\Documents\paperWithWaliu\pySchizo 6 Acc + AUC - Emmanuel\pySchizo 6 Acc + AUC - Emmanuel\lmsu"
    
    extractor_py = os.path.join(base_dir, "extractor_koopman_v15.py")
    extractor_ipynb = os.path.join(base_dir, "extractor_koopman_v15.ipynb")
    py_to_ipynb(extractor_py, extractor_ipynb)
    
    classifier_py = os.path.join(base_dir, "classifier_All-ACC-opt.py")
    classifier_ipynb = os.path.join(base_dir, "classifier_All-ACC-opt.ipynb")
    py_to_ipynb(classifier_py, classifier_ipynb)
    
    print("Done converting.")
