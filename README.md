# Species Details Analyzer

A Streamlit app that describes a species from a picture or input, in English and Bangla.

## How it works

- Interface: Streamlit (`app.py`)
- Descriptions come from a model served by the Groq API
- You need your own Groq API key, set as `GROQ_API_KEY` in a `.env` file that you do not commit

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```
