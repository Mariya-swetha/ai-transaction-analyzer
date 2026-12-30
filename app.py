import gradio as gr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tempfile
from sklearn.ensemble import IsolationForest

def analyze_transactions(file_path, contamination):
    if file_path is None:
        raise gr.Error("Please upload a CSV file.")

    df = pd.read_csv(file_path)
    required = [
        "transaction_id", "transaction_date", "amount",
        "merchant_category", "country", "transaction_type"
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise gr.Error("Missing columns: " + ", ".join(missing))
    if len(df) < 10:
        raise gr.Error("Upload at least 10 rows.")

    df = df.copy()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"], errors="coerce"
    )
    if df["amount"].isna().any() or not np.isfinite(df["amount"]).all():
        raise gr.Error("Amounts must be valid numbers.")
    if df["transaction_date"].isna().any():
        raise gr.Error("Some transaction dates are invalid.")

    features = pd.DataFrame(index=df.index)
    features["log_amount"] = np.log1p(df["amount"].abs())
    features["is_negative"] = (df["amount"] < 0).astype(int)
    features["hour"] = df["transaction_date"].dt.hour
    features["day_of_week"] = df["transaction_date"].dt.dayofweek

    categorical = pd.get_dummies(
        df[["merchant_category", "country", "transaction_type"]]
        .fillna("Unknown").astype(str),
        dtype=float
    )
    X = pd.concat([features, categorical], axis=1)

    model = IsolationForest(
        n_estimators=200,
        contamination=float(contamination),
        random_state=42
    )
    predictions = model.fit_predict(X)
    df["anomaly_score"] = -model.decision_function(X)
    df["review_flag"] = np.where(predictions == -1, "Review", "Typical")

    results = df.sort_values("anomaly_score", ascending=False)
    review_count = int((predictions == -1).sum())
    summary = (
        "## Transaction Analysis Summary\n"
        f"- Total transactions: **{len(df)}**\n"
        f"- Flagged for review: **{review_count}**\n"


        f"- Typical: **{len(df) - review_count}**\n"
        f"- Total value: **${df['amount'].sum():,.2f}**\n\n"
        "A Review flag is not proof of financial crime."
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["anomaly_score"], bins=15, edgecolor="black")
    ax.set_title("Anomaly Score Distribution")
    ax.set_xlabel("Anomaly score (higher = more unusual)")
    ax.set_ylabel("Number of transactions")
    fig.tight_layout()

    with tempfile.NamedTemporaryFile(
        suffix=".csv", delete=False
    ) as temp:
        results.to_csv(temp.name, index=False)
        output_path = temp.name

    return summary, results, fig, output_path

with gr.Blocks(title="AI Financial Transaction Analyzer") as demo:
    gr.Markdown(
        "# AI Financial Transaction Analyzer\n"
        "Upload synthetic transaction data to explore unusual patterns."
    )
    file_input = gr.File(
        label="Upload transaction CSV",
        file_types=[".csv"],
        type="filepath"
    )
    contamination = gr.Slider(
        minimum=0.01, maximum=0.20, value=0.05, step=0.01,
        label="Estimated anomaly proportion"
    )
    analyze_button = gr.Button("Analyze Transactions")
    summary_output = gr.Markdown()
    table_output = gr.Dataframe(label="Analysis results")
    chart_output = gr.Plot(label="Anomaly score distribution")
    download_output = gr.File(label="Download analyzed CSV")

    analyze_button.click(
        fn=analyze_transactions,
        inputs=[file_input, contamination],
        outputs=[
            summary_output, table_output, chart_output, download_output
        ]
    )

if __name__ == "__main__":
    demo.launch()
