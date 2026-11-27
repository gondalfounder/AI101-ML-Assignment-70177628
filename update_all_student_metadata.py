"""
Comprehensive Script to update all student metadata across the entire repository:
Student Name: Malik Muhammad Atif Iqbal
Sap ID: 70177628
Section: B
GitHub Repository: https://github.com/gondalfounder/AI101-ML-Assignment-70177628
"""

import os
import glob
import nbformat

NAME = "Malik Muhammad Atif Iqbal"
SAP_ID = "70177628"
SECTION = "B"
REPO = "https://github.com/gondalfounder/AI101-ML-Assignment-70177628"
INSTRUCTOR = "Dr. Muhammad Awais, AI Architect"
DEPT = "Department of Intelligent Systems, The University of Lahore"

print("[Metadata Updater] Starting repository-wide student metadata update...")

# ==============================================================================
# 1. Update LaTeX files
# ==============================================================================
tex_files = glob.glob("**/*.tex", recursive=True)
for t_path in tex_files:
    with open(t_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    new_content = content.replace("[Student Name]", NAME).replace("Muhammad Ahmad", NAME)
    new_content = new_content.replace("[Section]", SECTION)
    new_content = new_content.replace("Roll No: 70177628", f"Sap ID: {SAP_ID}")
    new_content = new_content.replace("Roll No. 70177628", f"Sap ID: {SAP_ID}")
    new_content = new_content.replace("Roll Number: 70177628", f"Sap ID: {SAP_ID}")
    
    if new_content != content:
        with open(t_path, "w", encoding="utf-8") as f:
            f.write(new_content)
        print(f" -> Updated LaTeX: {t_path}")

# ==============================================================================
# 2. Update Generator Scripts & Build Scripts
# ==============================================================================
py_scripts = [
    "generate_report_pdf.py",
    "generate_report_docx.py",
    "generate_b1_report_pdf.py",
    "generate_b1_report_docx.py",
    "generate_c2_report_pdf.py",
    "build_and_execute_notebook.py",
    "build_and_execute_b1_notebook.py",
    "build_and_execute_c2_notebook.py"
]

for script in py_scripts:
    if os.path.exists(script):
        with open(script, "r", encoding="utf-8") as f:
            code = f.read()
        
        new_code = code.replace("[Student Name]", NAME).replace("Muhammad Ahmad", NAME)
        new_code = new_code.replace("[Section]", SECTION)
        new_code = new_code.replace("Roll No: 70177628", f"Sap ID: {SAP_ID}")
        new_code = new_code.replace("Roll No. 70177628", f"Sap ID: {SAP_ID}")
        new_code = new_code.replace("Roll Number: 70177628", f"Sap ID: {SAP_ID}")
        # Specific patterns in scripts
        new_code = new_code.replace(
            "**Student Roll No:** 70177628 | **Section:** B",
            f"**Student Name:** {NAME}  \\n**Sap ID:** {SAP_ID} | **Section:** {SECTION}"
        )
        
        if new_code != code:
            with open(script, "w", encoding="utf-8") as f:
                f.write(new_code)
            print(f" -> Updated Script: {script}")

# ==============================================================================
# 3. Update Jupyter Notebooks (.ipynb)
# ==============================================================================

# A1 Notebook
a1_path = "A1_Breast_Cancer/A1_notebook.ipynb"
if os.path.exists(a1_path):
    nb = nbformat.read(a1_path, as_version=4)
    c0 = nb.cells[0]['source']
    header_a1 = f"""# Task A1: Breast Cancer Diagnosis from Cell-Nucleus Measurements
**Course:** AI-101 Introduction to Artificial Intelligence  
**Department:** {DEPT}  
**Instructor:** {INSTRUCTOR}  
**Modality:** Pool A — Numerical (Tabular) Data  

---

### Student Identification:
* **Student Name:** {NAME}  
* **Sap ID:** {SAP_ID}  
* **Section:** {SECTION}  
* **GitHub Repository:** [{REPO}]({REPO})  

---
"""
    if "### Notebook Contents:" in c0:
        contents_part = c0[c0.find("### Notebook Contents:"):]
        nb.cells[0]['source'] = header_a1 + contents_part
    else:
        nb.cells[0]['source'] = header_a1 + "\n" + c0
    nbformat.write(nb, a1_path)
    print(f" -> Updated Notebook: {a1_path}")

# B1 Notebook
b1_path = "B1_Fake_Job_Postings/B1_notebook.ipynb"
if os.path.exists(b1_path):
    nb = nbformat.read(b1_path, as_version=4)
    c0 = nb.cells[0]['source']
    header_b1 = f"""# Task B1: Detecting Fraudulent Job Postings (EMSCAD)
**Course:** AI-101 Introduction to Artificial Intelligence  
**Department:** {DEPT}  
**Instructor:** {INSTRUCTOR}  
**Modality:** Pool B — Mixed Data (Numerical + Categorical + Free Text)  

---

### Student Identification:
* **Student Name:** {NAME}  
* **Sap ID:** {SAP_ID}  
* **Section:** {SECTION}  
* **GitHub Repository:** [{REPO}]({REPO})  

---
"""
    if "### Notebook Outline:" in c0:
        contents_part = c0[c0.find("### Notebook Outline:"):]
        nb.cells[0]['source'] = header_b1 + contents_part
    else:
        nb.cells[0]['source'] = header_b1 + "\n" + c0
    nbformat.write(nb, b1_path)
    print(f" -> Updated Notebook: {b1_path}")

# C2 Notebook
c2_path = "C2_News_Summarisation/C2_notebook.ipynb"
if os.path.exists(c2_path):
    nb = nbformat.read(c2_path, as_version=4)
    c0 = nb.cells[0]['source']
    c0_new = c0.replace("Muhammad Ahmad", NAME)
    c0_new = c0_new.replace("Roll Number: 70177628", f"Sap ID: {SAP_ID}")
    c0_new = c0_new.replace("Roll No: 70177628", f"Sap ID: {SAP_ID}")
    nb.cells[0]['source'] = c0_new
    nbformat.write(nb, c2_path)
    print(f" -> Updated Notebook: {c2_path}")

print("[Metadata Updater] All student metadata successfully updated!")
