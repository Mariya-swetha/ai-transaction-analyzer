# AI Financial Transaction Analyzer

A beginner learning project that flags unusual transactions for human review, using Isolation Forest (scikit-learn) and a Gradio web app. Built from a guide, with AI help.

## Features
- Upload a CSV of transactions
- See an anomaly score and a Review/Typical label for each row
- View a chart of the scores and download the results

## How to run (Google Colab)
1. Upload `app.py` and `sample_transactions.csv` to Colab.
2. Run `!pip -q install pandas numpy scikit-learn matplotlib gradio`
3. Run:

       from app import demo
       demo.launch(share=True)

4. Open the link and upload `sample_transactions.csv`.

## Limitations
This is a prototype tested on synthetic data. It is not a validated AML control, and a Review flag is not proof of fraud or money laundering.
