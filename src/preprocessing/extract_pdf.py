# -----------------------------
# clean_dataset.py
# -----------------------------
"""
Module for extracting patient data from PDF files and saving them to a CSV file.
Handles:
- Camelot table extraction
- OCR-based extraction for follicles & patient response
- Data normalization (Age, Patient Response)
"""

# -----------------------------
# Imports
# -----------------------------
import camelot
import pytesseract
from pdf2image import convert_from_path
import pandas as pd
import re
from datetime import datetime

# -----------------------------
# Helper functions
# -----------------------------
def calculate_age(birth_date_str):
    """Convert birth date string (dd/mm/yy or dd/mm/yyyy) to age in years."""
    day, month, year = birth_date_str.split("/")
    if len(year) == 2:
        year = "19" + year if int(year) > 25 else "20" + year
    birth = datetime(int(year), int(month), int(day))
    today = datetime.today()
    age = today.year - birth.year
    if (today.month, today.day) < (birth.month, birth.day):
        age -= 1
    return float(age)

def extract_cycle_number(cycle_text):
    """Extract number from cycle text (e.g., '2nd' → 2)"""
    match = re.search(r'\d+', cycle_text)
    return int(match.group()) if match else 0

def normalize_response(text):
    """Normalize patient response to 'optimal', 'high', or 'low'."""
    text = str(text).lower()
    if "optimal" in text:
        return "optimal"
    elif "high" in text:
        return "high"
    elif "low" in text:
        return "low"
    else:
        return "optimal"

def extract_e2_day5(df):
    """Extract E2 Day 5 value from the monitoring table."""
    j5_row = df[df.apply(lambda row: row.astype(str).str.contains("J 5").any(), axis=1)]
    if j5_row.empty:
        return ""
    row_text = " ".join(j5_row.astype(str).values.flatten())
    numbers = re.findall(r'[\d\.]+', row_text)
    for num in numbers:
        if 10 < float(num) < 500:
            return num
    return ""

def extract_patient_info(df):
    """Extract patient info (ID, protocol, age, AMH, AFC, cycle_number) from Camelot table."""
    def get_value(keyword):
        row = df[df[0].str.contains(keyword, na=False)]
        return row.iloc[0, 1].strip() if not row.empty else ""

    patient_id = get_value("Name")
    protocol = get_value("Protocol")
    birth_date = calculate_age(get_value("Birth date"))
    amh = get_value("AMH")
    afc = get_value("AFC")
    cycle_number = extract_cycle_number(get_value("Cycle number"))

    return patient_id, protocol, birth_date, amh, afc, cycle_number

# -----------------------------
# Main extraction function
# -----------------------------
def extract_patient_data(pdf_path, csv_output_path):
    """
    Extract patient info from PDF and append it to CSV.
    Uses Camelot for structured tables and OCR for unstructured data.
    """
    # ----- Camelot extraction -----
    tables = camelot.read_pdf(pdf_path, pages='all', flavor='stream')
    info_df = tables[0].df
    info_df.columns = [0, 1]
    patient_id, protocol, birth_date, amh, afc, cycle_number = extract_patient_info(info_df)

    monitoring_df = tables[1].df
    e2_day5 = extract_e2_day5(monitoring_df)

    # ----- OCR for n_follicles and patient response -----
    pages = convert_from_path(pdf_path)
    ocr_pages = [pytesseract.image_to_string(page) for page in pages]

    n_follicles = ""
    patient_response = ""

    for page_text in reversed(ocr_pages):
        lines = page_text.split("\n")
        for line in reversed(lines):
            clean = line.strip()
            if "number of follicles" in clean.lower() and not n_follicles:
                n_follicles = re.findall(r'\d+', clean)
                n_follicles = n_follicles[0] if n_follicles else "0"
            
            if "the patient has" in clean.lower() and not patient_response:
                    raw_response = clean.lower().replace("the patient has", "").strip()
                    patient_response = normalize_response(raw_response)
            if n_follicles and patient_response:
                break
        if n_follicles and patient_response:
            break

    n_follicles = n_follicles or "0"
    patient_response = patient_response or "optimal"

    # ----- Final DataFrame -----
    final_df = pd.DataFrame([{
        "patient_id": patient_id,
        "cycle_number": cycle_number,
        "Age": birth_date,
        "Protocol": protocol,
        "AMH": amh,
        "n_Follicles": n_follicles,
        "E2_day5": e2_day5,
        "AFC": afc,
        "Patient Response": patient_response
    }])

    # Append or create CSV
    try:
        df_original = pd.read_csv(csv_output_path)
        df_merged = pd.concat([df_original, final_df], ignore_index=True)
    except FileNotFoundError:
        df_merged = final_df

    df_merged.to_csv(csv_output_path, index=False)
    print(f"Extraction complete! Data saved to {csv_output_path}")




def extract_patient_data_without_result(pdf_path):
    """
    Extract patient info from PDF and append it to CSV.
    Uses Camelot for structured tables and OCR for unstructured data.
    """
    # ----- Camelot extraction -----
    tables = camelot.read_pdf(pdf_path, pages='all', flavor='stream')
    info_df = tables[0].df
    info_df.columns = [0, 1]
    patient_id, protocol, birth_date, amh, afc, cycle_number = extract_patient_info(info_df)

    monitoring_df = tables[1].df
    e2_day5 = extract_e2_day5(monitoring_df)

    # ----- OCR for n_follicles and patient response -----
    pages = convert_from_path(pdf_path)
    ocr_pages = [pytesseract.image_to_string(page) for page in pages]

    n_follicles = ""
    

    for page_text in reversed(ocr_pages):
        lines = page_text.split("\n")
        for line in reversed(lines):
            clean = line.strip()
            if "number of follicles" in clean.lower() and not n_follicles:
                n_follicles = re.findall(r'\d+', clean)
                n_follicles = n_follicles[0] if n_follicles else "0"
            
                
            if n_follicles :
                break
        if n_follicles :
            break

    n_follicles = n_follicles or "0"
    

    # ----- Final DataFrame -----
    final_df = pd.DataFrame([{
        "patient_id": patient_id,
        "cycle_number": cycle_number,
        "Age": birth_date,
        "Protocol": protocol,
        "AMH": amh,
        "n_Follicles": n_follicles,
        "E2_day5": e2_day5,
        "AFC": afc,
        
    }])

    return final_df


pdf_path = r"E:\test_tanitai\data\raw\sample.pdf"

csv_output_path = r"E:\test_tanitai\data\processed\patients_+_row.csv"
extract_patient_data(pdf_path, csv_output_path)