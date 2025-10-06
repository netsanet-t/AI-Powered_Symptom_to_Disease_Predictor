# AI-Powered Symptom-to-Disease Predictor

An interactive AI web application that predicts possible diseases based on user-reported symptoms using a fine-tuned **BERT model**. The app provides **top 3 disease predictions** along with **confidence scores** and **basic health advice**.

---

## Features

- Predicts diseases from user symptoms in natural language.
- Displays **top 3 predicted diseases** with confidence percentages.
- Provides **basic recommendations/advice** for each predicted disease.
- CPU-compatible — no GPU required.
- Interactive and user-friendly web interface built with **Streamlit**.

---

## Project Structure

AI-Powered_Symptom_to_Disease_Predictor/
│
├─ app.py # Streamlit web app
├─ symptom_disease_bert/ # Fine-tuned BERT model folder
├─ label_encoder.pkl # LabelEncoder for disease names
├─ README.md
└─ requirements.txt # (Optional) List of dependencies

yaml
Copy code

---

## Installation (Windows)

1. **Clone or download the repository**.
2. **Open terminal** in the project folder.
3. **Create a virtual environment**:

```bash
python -m venv health_ai_env
Activate the environment:

powershell
Copy code
# PowerShell
.\health_ai_env\Scripts\Activate.ps1
# Or if execution policy blocks it
.\health_ai_env\Scripts\activate.bat
Install dependencies:

bash
Copy code
pip install --upgrade pip
pip install streamlit torch transformers scikit-learn
Running the App
bash
Copy code
streamlit run app.py
Open the browser at http://localhost:8501.

Enter symptoms (comma or space separated).

View top 3 predicted diseases with confidence scores and health advice.

How It Works
User inputs symptoms in natural language.

BERT tokenizer converts the text into tokens.

Fine-tuned BERT model predicts disease probabilities.

Softmax converts logits to probabilities.

Top 3 predictions are displayed with advice.

Adding More Diseases
Update the recommendations dictionary in app.py with new disease names and corresponding advice.

Requirements
Python 3.9+ (64-bit recommended)

Windows, Linux, or macOS

Packages:

streamlit

torch

transformers

scikit-learn

Author
Netsanet Teklegiorgis Brhane
GitHub: https://github.com/netsanet-t