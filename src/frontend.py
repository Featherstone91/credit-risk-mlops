import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

st.set_page_config(
    page_title="Credit Risk Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("Credit Risk Analytics")
st.caption(
    "Machine learning-powered credit default assessment"
)

st.sidebar.header("System Information")
st.sidebar.write("Model: Random Forest")
st.sidebar.write("Prediction horizon: Next month")
st.sidebar.write("Currency: New Taiwan Dollar (NTD)")

try:
    health = requests.get(
        f"{API_URL}/health", timeout=5
    )
    health.raise_for_status()
    health_data = health.json()

    if health_data.get("model_loaded"):
        st.sidebar.success("Prediction API online")
        st.sidebar.write(
            f"Model version: {health_data['model_version']}"
        )
    else:
        st.sidebar.error("Model unavailable")

except requests.RequestException:
    st.sidebar.error("Prediction API offline")

profile = st.selectbox(
    "Select a customer profile",
    [
        "Low-risk customer",
        "High-risk customer",
        "Custom customer"
    ]
)

if profile == "High-risk customer":
    limit = 50000
    statuses = [3, 3, 2, 2, 2, 2]
    balances = [49000, 48000, 47000,
                46000, 45000, 44000]
    payments = [0, 500, 0, 500, 1000, 500]

elif profile == "Low-risk customer":
    limit = 200000
    statuses = [-1, -1, -1, -1, -1, -1]
    balances = [15000, 14000, 16000,
                12000, 13000, 10000]
    payments = [14000, 16000, 12000,
                13000, 10000, 12000]

else:
    limit = 100000
    statuses = [0] * 6
    balances = [0] * 6
    payments = [0] * 6

st.divider()
st.subheader("Customer Financial Information")

credit_limit = st.number_input(
    "Credit limit (NTD)",
    min_value=1,
    value=limit,
    step=10000,
    key=f"{profile}_limit"
)

st.subheader("Six-Month Financial History")

st.caption(
    "Month 1 is the most recent month. "
    "Positive repayment status values indicate "
    "months of payment delay."
)

status_labels = {
    -2: "No credit consumption",
    -1: "Paid in full",
    0: "Revolving credit"
}

for i in range(1, 10):
    status_labels[i] = f"{i} month(s) overdue"

status_fields = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

customer = {"LIMIT_BAL": int(credit_limit)}
history = []

for i in range(6):

    st.markdown(f"**Month {i + 1}**")

    col1, col2, col3 = st.columns(3)

    with col1:
        status = st.selectbox(
            "Repayment status",
            options=list(status_labels.keys()),
            index=statuses[i] + 2,
            format_func=lambda x: status_labels[x],
            key=f"{profile}_status_{i}"
        )

    with col2:
        balance = st.number_input(
            "Statement balance (NTD)",
            value=balances[i],
            step=1000,
            key=f"{profile}_balance_{i}"
        )

    with col3:
        payment = st.number_input(
            "Payment amount (NTD)",
            min_value=0,
            value=payments[i],
            step=1000,
            key=f"{profile}_payment_{i}"
        )

    customer[status_fields[i]] = int(status)
    customer[f"BILL_AMT{i + 1}"] = int(balance)
    customer[f"PAY_AMT{i + 1}"] = int(payment)

    history.append({
        "Month": f"Month {i + 1}",
        "Statement Balance": balance,
        "Payment": payment
    })

st.divider()
st.subheader("Financial Overview")

col1, col2, col3 = st.columns(3)

utilization = (
    customer["BILL_AMT1"] / credit_limit * 100
)

col1.metric(
    "Credit Limit",
    f"NT${credit_limit:,}"
)

col2.metric(
    "Latest Statement Balance",
    f"NT${customer['BILL_AMT1']:,}"
)

col3.metric(
    "Credit Utilization",
    f"{utilization:.1f}%"
)

history_df = pd.DataFrame(history).set_index("Month")

st.bar_chart(history_df)

st.divider()

if st.button(
    "Assess Credit Risk",
    type="primary",
    use_container_width=True
):

    try:
        with st.spinner("Analyzing credit risk..."):

            response = requests.post(
                f"{API_URL}/predict",
                json=customer,
                timeout=30
            )

            response.raise_for_status()
            result = response.json()

        probability = result["default_probability"]

        st.subheader("Credit Risk Assessment")

        col1, col2 = st.columns(2)

        col1.metric(
            "Estimated Default Probability",
            f"{probability:.2%}"
        )

        col2.metric(
            "Predicted Class",
            result["predicted_class"]
        )

        st.progress(probability)

        if result["prediction"] == 1:
            st.error(
                "The model predicts a credit default."
            )
        else:
            st.success(
                "The model predicts no credit default."
            )

        st.caption(
            f"Model: {result['model_name']} | "
            f"Version: {result['model_version']}"
        )

        with st.expander("View raw API response"):
            st.json(result)

    except requests.RequestException as error:
        st.error(f"Prediction request failed: {error}")

st.divider()
st.caption(
    "Educational MLOps prototype. "
    "Model probabilities have not been calibrated. "
    "Not intended for actual lending decisions."
)
