# 💳 Payments Reconciliation System (AI-Native)

## 📌 Problem
A payments platform records transactions instantly, but bank settlements occur later.  
At month-end, both should match — but they don’t.

This project detects and explains **financial mismatches**.

---

## 🚀 Features

- Detects:
  - Missing settlements
  - Timing differences (expected vs unexpected)
  - Duplicate settlements
  - Rounding discrepancies
  - Invalid refunds

- Provides:
  - Gap breakdown (fully explained financial difference)
  - Root cause analysis
  - Clean reconciliation report
  - Test suite validation

---

## 🧠 Key Highlights

- Financial gap explained up to **99.99% accuracy**
- Handles real-world issues like:
  - Bank truncation vs rounding
  - Settlement delays
  - Data integrity failures

---

## 📂 Project Structure
src/ → Core reconciliation logic
outputs/ → Sample output report
demo/ → Screenshot of execution



---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python src/reconciliation.py

📊 Sample Output

Check:

outputs/sample_output.txt
🖼️ Demo

⚠️ Limitations
Assumes consistent txn_id across systems
Does not handle partial settlements
No customer-level reconciliation
🧪 Tests

Includes 14 test cases validating:

Detection accuracy
Financial correctness
Edge cases