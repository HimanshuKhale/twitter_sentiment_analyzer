# SAAI X Mood Streamlit App

This converts the script workflow into a Streamlit app.

## Files

- `streamlit_app.py`
- `requirements_streamlit.txt`

Copy `streamlit_app.py` into your project root:

```text
E:\twitter_scrapper\streamlit_app.py
```

Your project should already contain:

```text
scripts\x_live_scroll_to_csv.py
src\impact_multiplier.py
src\user_categorizer.py
src\report_layer.py
```

## Install

```powershell
cd E:\twitter_scrapper
venv\Scripts\activate

pip install -r requirements_streamlit.txt
playwright install chromium
```

## Run

```powershell
streamlit run streamlit_app.py
```

## Usage

1. Enter topic keyword, e.g. `RCB`.
2. Select mode: `latest` is recommended.
3. Keep `Open visible browser` checked.
4. Click `Generate Mood Report`.
5. If X asks login, complete login in the browser window.
6. Wait until the app collects posts and generates the PDF.
7. Download raw CSV, scored CSV, and PDF report.

## Optional trained model

The app can use:

```text
artifacts\best_model\full_pipeline.pkl
```

The model must be a sklearn-compatible pipeline with:

```python
predict(list_of_texts)
```

If no model is used, the app uses a simple fallback sentiment scorer for demo purposes.
