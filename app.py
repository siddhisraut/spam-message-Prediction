
import streamlit as st
import pandas as pd
import requests
import plotly.express as px

# Page Configuration
st.set_page_config(
    page_title="Spam Message Analytics",
    page_icon="📩",
    layout="wide"
)

# Load Dataset
df = pd.read_csv("spam.csv", encoding="latin-1")

# Prepare Dataset
df = df[["v1", "v2"]]
df.columns = ["Category", "Message"]

df["Category"] = df["Category"].str.lower().str.strip()

# Sidebar Navigation
st.sidebar.title("📩 SPAM ANALYTICS")
st.sidebar.caption("MESSAGE CLASSIFICATION SYSTEM")

page = st.sidebar.selectbox(
    "Select Module",
    [
        "Dashboard",
        "Message Scanner",
        "Message Explorer"
    ]
)

st.sidebar.divider()
st.sidebar.info("Machine Learning: Multinomial Naive Bayes")


# DASHBOARD PAGE
if page == "Dashboard":

    st.title("📩 Spam Message Analytics")
    st.caption("Intelligent Message Classification Dashboard")

    st.write(
        "Analyze spam messages, legitimate messages and message patterns."
    )

    st.divider()

    # Summary Metrics
    total = len(df)

    spam_count = (df["Category"] == "spam").sum()

    ham_count = (df["Category"] == "ham").sum()

    spam_percentage = (spam_count / total) * 100 if total > 0 else 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Messages", total)

    c2.metric("Spam Messages", spam_count)

    c3.metric("Not Spam Messages", ham_count)

    c4.metric("Spam Percentage", f"{spam_percentage:.2f}%")

    st.divider()

    # Message Category Analysis
    left, right = st.columns(2)

    with left:

        st.subheader("Message Classification")

        category_data = df["Category"].value_counts().reset_index()

        category_data.columns = ["Category", "Messages"]

        fig1 = px.pie(
            category_data,
            names="Category",
            values="Messages",
            hole=0.45,
            title="Spam vs Not Spam"
        )

        st.plotly_chart(fig1, use_container_width=True)

    with right:

        st.subheader("Message Length Analysis")

        df["Message Length"] = df["Message"].astype(str).str.len()

        fig2 = px.histogram(
            df,
            x="Message Length",
            color="Category",
            title="Message Length Distribution",
            barmode="overlay"
        )

        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # Word Length Analysis
    st.subheader("Average Message Length")

    length_data = df.groupby("Category")["Message Length"].mean().reset_index()

    length_data.columns = ["Category", "Average Length"]

    fig3 = px.bar(
        length_data,
        x="Category",
        y="Average Length",
        color="Category",
        title="Average Message Length by Category"
    )

    st.plotly_chart(fig3, use_container_width=True)


# MESSAGE PREDICTION PAGE
elif page == "Message Scanner":

    st.title("🔍 Message Classification")

    st.caption("AI-Based Spam and Not Spam Prediction")

    st.write(
        "Enter an SMS message and check whether it is spam or legitimate."
    )

    st.divider()

    with st.form("spam_prediction"):

        message = st.text_area(
            "Enter Your Message",
            height=150,
            placeholder="Type your SMS message here..."
        )

        submit = st.form_submit_button(
            "Analyze Message",
            use_container_width=True
        )

    if submit:

        if message.strip() == "":

            st.warning("Please enter a message.")

        else:

            api_url = "http://127.0.0.1:8000/predict-spam"

            try:

                response = requests.post(
                    api_url,
                    json={"message": message},
                    timeout=30
                )

                response.raise_for_status()

                result = response.json()

                prediction = result["message_details"]["prediction"]

                category = result["message_details"]["result"]

                probability = result["probability"]

                st.divider()

                st.subheader("Message Analysis Result")

                if prediction.lower() == "spam":

                    st.error("🚨 SPAM MESSAGE DETECTED")

                else:

                    st.success("✅ NOT SPAM MESSAGE")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Spam Probability",
                        f'{probability["spam"]}%'
                    )

                with col2:

                    st.metric(
                        "Not Spam Probability",
                        f'{probability["not_spam"]}%'
                    )

                st.write("**Classification:**", category)

                st.write("**Input Message:**", message)

            except requests.exceptions.RequestException as error:

                st.error(f"API Error: {error}")

            except (KeyError, ValueError):

                st.error("Unable to read prediction result.")


# MESSAGE EXPLORER PAGE
elif page == "Message Explorer":

    st.title("📂 Message Data Explorer")

    st.caption("Explore and Search SMS Dataset Records")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.metric("Total Records", df.shape[0])

    with col2:

        st.metric("Total Features", df.shape[1])

    st.divider()

    # Category Filter
    category = st.selectbox(
        "Select Message Category",
        ["All", "spam", "ham"]
    )

    if category == "spam":

        filtered_df = df[df["Category"] == "spam"]

    elif category == "ham":

        filtered_df = df[df["Category"] == "ham"]

    else:

        filtered_df = df

    # Search Message
    search = st.text_input("Search Message")

    if search:

        filtered_df = filtered_df[
            filtered_df["Message"].str.contains(
                search,
                case=False,
                na=False
            )
        ]

    st.metric("Filtered Messages", len(filtered_df))

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    # Download Records
    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Message Records",
        data=csv,
        file_name="spam_message_records.csv",
        mime="text/csv"
    )
