import argparse
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Spacer, PageBreak
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet

# ----------------------------------------------------
# Detect suspicious transactions
# ----------------------------------------------------
def detect_suspicious_transactions(df):
    model = IsolationForest(contamination=0.05, random_state=42)
    df["anomaly"] = model.fit_predict(df[["amount", "quantity"]])
    return df[df["anomaly"] == -1]

# ----------------------------------------------------
# Scatter Graph
# ----------------------------------------------------
def generate_main_scatter(df, suspicious_df, out="scatter.png"):
    plt.figure(figsize=(10, 6))

    normal = df[df["anomaly"] == 1]
    plt.scatter(normal["amount"], normal["quantity"], alpha=0.5, s=40, label="Normal", color="blue")

    plt.scatter(
        suspicious_df["amount"], suspicious_df["quantity"],
        alpha=0.9, s=80, marker="x", label="Suspicious", color="red"
    )

    plt.title("Amount vs Quantity (Suspicious Highlighted)")
    plt.xlabel("Amount")
    plt.ylabel("Quantity")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    return out

# ----------------------------------------------------
# Transaction Bar Chart for a single client
# ----------------------------------------------------
def generate_transaction_bar(df, out="transaction_bar.png"):
    plt.figure(figsize=(10, 5))

    colors = ['red' if x == -1 else 'blue' for x in df["anomaly"]]
    plt.bar(range(len(df)), df["amount"], color=colors)
    plt.xlabel("Transaction Index")
    plt.ylabel("Amount")
    plt.title("Transactions (Red=Suspicious, Blue=Normal)")
    plt.xticks(range(len(df)), df.get("transaction_id", range(len(df))), rotation=45)
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()
    return out

# ----------------------------------------------------
# PDF Builder
# ----------------------------------------------------
def generate_pdf(df, suspicious_df, scatter_path, bar_path, client_id, out="STR_Report.pdf"):

    total_tx = len(df)
    suspicious_count = len(suspicious_df)

    doc = SimpleDocTemplate(out, pagesize=A4)
    styles = getSampleStyleSheet()
    content = []

    # HEADER
    content.append(Paragraph(f"<b>SUSPICIOUS TRANSACTION REPORT - Client {client_id}</b>", styles["Title"]))
    content.append(Spacer(1, 20))

    # EXECUTIVE SUMMARY
    content.append(Paragraph("<b>1. Executive Summary</b>", styles["Heading2"]))
    summary_text = f"""
    <b>Total Transactions Analyzed:</b> {total_tx}<br/>
    <b>Suspicious Transactions Identified:</b> {suspicious_count}<br/><br/>
    Transactions flagged using Isolation Forest anomaly detection.
    """
    content.append(Paragraph(summary_text, styles["Normal"]))
    content.append(Spacer(1, 20))

    # SCATTER PLOT
    content.append(Paragraph("<b>2. Visual Analysis</b>", styles["Heading2"]))
    content.append(Paragraph("Scatter plot showing normal vs suspicious transactions.", styles["Normal"]))
    content.append(Spacer(1, 10))
    content.append(Image(scatter_path, width=400, height=300))
    content.append(Spacer(1, 20))

    content.append(PageBreak())

    # BAR CHART
    content.append(Paragraph("<b>3. Transaction Amounts</b>", styles["Heading2"]))
    content.append(Spacer(1, 10))
    content.append(Paragraph("Each transaction amount (Red=Suspicious, Blue=Normal).", styles["Normal"]))
    content.append(Spacer(1, 10))
    content.append(Image(bar_path, width=400, height=300))
    content.append(Spacer(1, 20))

    # DETAILED TRANSACTION LIST
    # content.append(Paragraph("<b>4. Detailed Suspicious Transactions</b>", styles["Heading2"]))
    # content.append(Spacer(1, 10))

    if suspicious_df.empty:
        content.append(Paragraph("No suspicious transactions detected.", styles["Normal"]))

    doc.build(content)
    return out

# ----------------------------------------------------
# MAIN
# ----------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate STR Report for a specific client")
    parser.add_argument("--input", required=True, help="CSV input file")
    parser.add_argument("--client_id", required=True, help="Client ID to generate report for")
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    # Filter for specific client
    client_df = df[df["client_id"] == args.client_id]
    if client_df.empty:
        print(f"No transactions found for client ID {args.client_id}")
        exit()

    # Detect suspicious transactions
    suspicious = detect_suspicious_transactions(client_df)

    # Generate graphs
    scatter_file = generate_main_scatter(client_df, suspicious)
    bar_file = generate_transaction_bar(client_df)

    # Generate PDF
    pdf_file = generate_pdf(client_df, suspicious, scatter_file, bar_file, args.client_id)

    # Summary print
    print(f"Suspicious Transactions Found: {len(suspicious)}")
    print(f"Scatter Graph: {scatter_file}")
    print(f"Transaction Bar Chart: {bar_file}")
    print(f"PDF Report Generated: {pdf_file}")
