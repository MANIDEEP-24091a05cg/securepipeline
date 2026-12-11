# ShieldAI: Zero-Leakage Multi-Modal AI Proxy

> **Use cloud AI on sensitive data. The cloud never sees the real values.**

ShieldAI is a local-first privacy gateway (FastAPI + Streamlit) that intercepts sensitive text, documents (PDF/TXT/code), and images before they leave your machine. Sensitive entities are detected locally, replaced with consistent session-scoped placeholder tokens (`[[TYPE_N]]`), stored encrypted in a local SQLite vault (Fernet), evaluated safely for local arithmetic (`<calc>`), and restored transparently in the final response.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI (localhost:8501)"] -->|"POST /session, /chat, /upload"| API["FastAPI Gateway (localhost:8000)"]
    API -->|"Images (EXIF strip + OCR + OpenCV face/QR blur)"| IMG["image_masker.py"]
    API -->|"PDF / TXT / Code"| FP["file_parser.py"]
    IMG -->|"OCR text"| PSEUDO["pseudonymizer.py"]
    FP -->|"Extracted text"| PSEUDO
    API -->|"Chat text"| PSEUDO
    PSEUDO -->|"{{ }} -> MANUAL, deny_terms -> CUSTOM, vault recall"| DET["detector.py (Presidio + spaCy + optional GLiNER)"]
    DET -->|"Leak check (score >= sensitivity threshold)"| PSEUDO
    PSEUDO <-->|"Fernet encrypted tokens"| VAULT["vault.py (SQLite)"]
    PSEUDO -->|"Metadata only (no raw values)"| AUDIT["audit.py (SQLite)"]
    API -->|"Sanitized prompt + optional masked PNG"| LLM["llm_client.py (Gemini primary -> Groq fallback)"]
    LLM -->|"Raw tokenized reply"| MATH["math_engine.py (AST evaluator for <calc>)"]
    MATH -->|"Evaluated tokens"| RESTORE["pseudonymizer.restore()"]
    RESTORE -->|"Restored reply + Wiretap diff"| UI
```

---

## Windows 11 Setup

1. **Python 3.11 & Dependencies**
   ```powershell
   cd "c:\Users\bingi\Desktop\vij hack\privacy-gateway"
   python -m pip install --default-timeout=120 -r requirements.txt
   python -m spacy download en_core_web_lg
   ```
2. **Tesseract OCR (for image uploads)**
   ```powershell
   winget install UB-Mannheim.TesseractOCR
   ```
3. **Environment Configuration (`.env`)**
   ```powershell
   Copy-Item .env.example .env
   python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
   ```
   Fill in `GEMINI_API_KEY`, `GROQ_API_KEY`, `VAULT_KEY`, and verify `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe`.

---

## How to Run

Open **two PowerShell terminals** inside `privacy-gateway`:

**Terminal 1 — FastAPI Backend (`localhost:8000`):**
```powershell
cd "c:\Users\bingi\Desktop\vij hack\privacy-gateway"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Streamlit Frontend (`localhost:8501`):**
```powershell
cd "c:\Users\bingi\Desktop\vij hack\privacy-gateway"
python -m streamlit run frontend/app.py --server.port 8501
```

**Run Automated Tests:**
```powershell
cd "c:\Users\bingi\Desktop\vij hack\privacy-gateway"
python -m pytest -v
```

---

## Domain Modes

| Mode | Behaviour |
|---|---|
| `general` | Masks all identity, financial, secret, medical, and internal infrastructure entities. |
| `finance` | Masks all sensitive entities; enables local AST `<calc>` math evaluation (active in all non-`code` modes whenever `AMOUNT` tokens exist). |
| `legal` | Masks PII and DOBs while preserving legal citations, statutory sections (`Section 138`, `Order VII Rule 11`, `(2019) 5 SCC 123`, `AIR 1973 SC 1461`, `IPC`/`CPC`), and non-DOB notice deadlines. |
| `medical` | Masks patient identities, DOBs, and `MEDICAL_RECORD_NO` while preserving diagnoses, medications, and clinical symptoms. |
| `code` | Disables `PERSON`, `LOCATION`, and `DATE_TIME` so identifiers/comments stay intact; masks API keys, secrets, passworded DSNs, emails, private IPs, and internal hostnames while preserving formatting/indentation. |

---

## Detected Entity Types

- **Identity**: `PERSON`, `EMAIL_ADDRESS`, `PHONE_NUMBER`, `IN_PHONE` (`+91` / 10-digit Indian mobile), `LOCATION`, `DATE_TIME` (DOB/birth context only), `AADHAAR` (12-digit with Verhoeff checksum), `PAN`, `ORGANIZATION` (GLiNER)
- **Financial**: `AMOUNT` (`₹`, `Rs`, `INR`, `$`, `USD`, `EUR` with Indian & Western grouping), `BANK_ACCOUNT` (9–18 digits near account context), `IFSC`, `GSTIN`, `UPI_ID` (excluding email domains), `CREDIT_CARD`, `IBAN_CODE`
- **Secrets & Infra**: `API_KEY` (`AKIA...`, `sk-...`, `ghp_...`, `AIza...`), `SECRET` (JWTs, PEM private key blocks, passworded DB connection strings, high-entropy `key`/`secret`/`token`/`password` assignments), `IP_ADDRESS` (including RFC1918 private IPs; excludes `127.0.0.1`/`localhost`), `INTERNAL_HOSTNAME` (`.internal`, `.local`, `.corp`, `.lan`, `.intranet`, `.private`, `INTERNAL_DOMAINS`)
- **Medical**: `MEDICAL_RECORD_NO` (MRN/UHID/patient ID near medical context), `HOSPITAL` (GLiNER)
- **Custom / Manual**: `CUSTOM` (`deny_terms` whole-word match), `MANUAL` (`{{...}}` forced manual overrides)

---

## 3-Minute Demo Script (Using `samples/`)

1. **Wiretap Invoice Math (`0:00–0:45`)**
   - Toggle **Wiretap view** ON and select mode **`finance`**.
   - Upload `samples/gst_invoice.pdf` (or click the **Invoice GST calculation** example button).
   - Ask: *"Calculate 18% GST and total payable on the subtotal."*
   - Point out the right-hand **What the cloud saw** column (category-coloured `[[PERSON_1]]`, `[[PAN_1]]`, `[[GSTIN_1]]`, `[[AMOUNT_1]]` pills) and the **Computed locally** card showing exact Indian-grouped INR math computed on your machine.
2. **Multi-Modal Image Redaction (`0:45–1:30`)**
   - Upload `samples/invoice_image.png` and ask: *"Verify the GSTIN and total payable in this invoice."*
   - Show the side-by-side **Your image** vs **What the cloud sees** view (EXIF stripped, filled bounding boxes with `[[TYPE_N]]` labels).
3. **Legal & Medical Domain Awareness (`1:30–2:15`)**
   - Switch to **`legal`**, upload `samples/legal_notice.txt`, and ask for a deadline summary — highlight that `Section 138`, `(2019) 5 SCC 123`, and `30/03/2026` stay visible while `Vikram Rao` and DOB are masked.
   - Switch to **`medical`**, upload `samples/discharge_summary.txt` — highlight that `Type 2 diabetes mellitus`, `Metformin 500mg`, and `Amlodipine 5mg` stay visible while `Priya Nair` and `MRN-2025-88412` are masked.
4. **Code Debugging + Manual Override (`2:15–3:00`)**
   - Switch to **`code`**, upload `samples/buggy_service.py`, and ask: *"Fix the discount bug and return the corrected function."*
   - Show that `sk-proj-...`, `AKIA...`, and `postgres://...` are masked while `calculate_discounted_total` compiles and runs after restoration.
   - Wrap any secret phrase in `{{Project Zephyr}}`, send once, then mention `Project Zephyr` without braces on the next turn to show session-wide **vault recall**.
