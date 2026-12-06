
import streamlit as st
import tempfile
import os

from predict import predict_video

st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🎥"
)

st.title("Human Activity Recognition")
st.write("CNN-LSTM Based Video Activity Prediction")

uploaded_file = st.file_uploader(
    "Upload an activity video",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_file:
    st.video(uploaded_file)

    if st.button("Predict Activity"):
        temp_path = None

        try:
            suffix = os.path.splitext(uploaded_file.name)[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp:
                temp.write(uploaded_file.getvalue())
                temp_path = temp.name

            with st.spinner("Analyzing video..."):
                result = predict_video(temp_path)

            st.success("Prediction completed!")

            st.subheader("Predicted Activity")
            st.title(result["activity"].upper())

            st.write(
                f"Model confidence: {result['confidence']:.2f}%"
            )

            st.subheader("Activity Scores")

            for activity, score in result["all_scores"].items():
                st.write(f"{activity}: {score}%")
                st.progress(min(score / 100, 1.0))

        except Exception as error:
            st.error(str(error))

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
