import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# ---------------------------------------------------
# Load Hugging Face Model
# ---------------------------------------------------
@st.cache_resource
def load_model():
    model_path = r"C:\Users\admin\OneDrive\문서\T-IQ_Project\models\Resume\resume_sentiment_analysis_model"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    return tokenizer, model

tokenizer, model = load_model()

# ---------------------------------------------------
# Prediction Function
# ---------------------------------------------------
def predict_sentiment(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )
    # Some models don't use token_type_ids
    inputs.pop("token_type_ids", None)

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    predicted_class = torch.argmax(probs).item()

    labels = {0: "NEGATIVE", 1: "POSITIVE"}

    return {
        "Sentiment": labels[predicted_class],
        "Confidence (%)": round(probs[0][predicted_class].item() * 100, 2)
    }

# ---------------------------------------------------
# Streamlit UI
# ---------------------------------------------------
def render_sentiment_analysis():
    st.title("Resume Sentiment Analysis")

    user_text = st.text_area("Drop the feedback of the employee:")

    if st.button("Analyze Sentiment"):
        result = predict_sentiment(user_text)
        st.subheader("Prediction Result")
        if result["Sentiment"] == "POSITIVE":
            st.success(f"Sentiment: {result['Sentiment']} ({result['Confidence (%)']}% confidence)")
        else:
            st.error(f"Sentiment: {result['Sentiment']} ({result['Confidence (%)']}% confidence)")

        st.subheader("Entered Text")
        st.write(user_text)

# ---------------------------------------------------
# Run directly if standalone
# ---------------------------------------------------
if __name__ == "__main__":
    render_sentiment_analysis()
