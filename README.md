# Intelligent Document Summarizer

## Features

- PDF and TXT summarization
- Mathematical solution summarization
- Key formulas extraction
- Final answer extraction
- User-controlled summary length
- Line-based summaries
- Paragraph-based summaries
- Streamlit interface

## Project Structure

app.py
.streamlit/
requirements.txt
README.md
utils/

## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
if needed
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install transformers streamlit PyPDF2

## Run

python --version
# Should show Python 3.10.x
python -c "import torch; print(torch.__version__)"
No error means it’s fixed 🎉
```bash
streamlit run app.py
```
