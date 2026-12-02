
import streamlit as st
import joblib

# Load the AI we trained in Google Colab
@st.cache_resource
def load_model():
    model = joblib.load("emotion_model.joblib")
    emotion_names = joblib.load("emotion_names.joblib")
    return model, emotion_names

model, emotion_names = load_model()

# Website appearance
st.set_page_config(
    page_title="EmotionAI",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 EmotionAI")
st.subheader("Your personal emotion-classification AI")

st.write(
    "Write a sentence below. My machine-learning model "
    "will estimate which emotion is expressed."
)

st.info(
    "This AI was trained by me using 16,000 labelled text examples."
)

# User input
with st.form("emotion_form"):
    sentence = st.text_area(
        "What would you like my AI to analyze?",
        placeholder="Example: I am so excited about my future!",
        height=120
    )

    submitted = st.form_submit_button("Analyze emotion")

# Process the user's sentence
if submitted:

    if not sentence.strip():
        st.warning("Please enter a sentence first.")

    else:
        probabilities = model.predict_proba([sentence])[0]

        best_index = probabilities.argmax()
        best_emotion = emotion_names[best_index]
        confidence = probabilities[best_index]

        st.divider()

        st.header("Your results")

        st.success(
            f"Predicted emotion: {best_emotion.upper()}"
        )

        st.metric(
            "Model's estimated probability",
            f"{confidence * 100:.2f}%"
        )

        st.subheader("All emotion predictions")

        for i, emotion in enumerate(emotion_names):
            score = float(probabilities[i])

            st.write(
                f"**{emotion.capitalize()} — {score * 100:.2f}%**"
            )

            st.progress(score)

        st.caption(
            "These are statistical estimates from a text classifier. "
            "They are not proof of someone's actual feelings."
        )

st.divider()

st.caption(
    "EmotionAI | Built and trained by me using Python and machine learning."
)
