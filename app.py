from sentence_transformers import SentenceTransformer
from sentence_transformers import util
import torch

model = SentenceTransformer("all-MiniLM-L6-v2")

from pypdf import PdfReader
import streamlit as st


# Persistent student name
if "student_name" not in st.session_state:
    st.session_state["student_name"] = ""

def save_name():
    st.session_state["student_name"] = st.session_state["name_input"]

def split_text(text, chunk_size=500, overlap=100):
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap value")
    chunks = []

    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        chunk = text[start:end]

        chunks.append(chunk)

        start = start + chunk_size - overlap

    return chunks

# Sidebar navigation
st.sidebar.title("StudyMate AI")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "My Notes", "AI Tutor", "Quizzes"]
)


# DASHBOARD
if page == "Dashboard":

    st.title("StudyMate AI")
    st.title("Dashboard")
    st.write("Welcome to your study space!")

    # Persistent name input
    name = st.text_input(
        "What should we call you?",
        value=st.session_state["student_name"],
        key="name_input",
        on_change=save_name
    )

    st.write("Your name is:", name)

    if st.button("Start studying"):
        if name.strip() == "":
            st.error("Please enter your name to start studying.")
        else:
            st.success(f"Welcome {name}! Let's get learning")

    # Study space
    with st.container():
        st.subheader("Your Study Space")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.write("📚 My Notes")
            st.caption("Upload your PDFs.")

        with col2:
            st.write("🤖 AI Tutor")
            st.caption("Ask questions.")

        with col3:
            st.write("🧠 Quizzes")
            st.caption("Test your knowledge.")

    # Study preferences form
    st.subheader("Your Study Preferences")

    with st.form("Study_form"):

        form_name = st.text_input("Your name")

        subject = st.selectbox(
            "Choose your subject",
            ["DAA", "Python", "Mathematics"]
        )

        hours = st.number_input(
            "Daily study hours",
            min_value=1,
            max_value=12
        )

        submitted = st.form_submit_button("Save")

    if submitted:
        st.success(f"Welcome {form_name}!")
        st.write("Your subject:", subject)
        st.write("Study hours:", hours)


# MY NOTES
elif page == "My Notes":

    st.title("My Notes")
    st.write("Upload and manage your notes.")

    uploaded_files = st.file_uploader(
        "Upload your PDF",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        for file in uploaded_files:

            st.success(f"Uploaded: {file.name}")

            reader = PdfReader(file)

            st.write("Total pages:", len(reader.pages))

            extracted_text = ""

            for pdf_page in reader.pages:
                text = pdf_page.extract_text()

                if text:
                    extracted_text += text + "\n"

            if extracted_text.strip():
                st.subheader("Extracted Text")
                st.text_area(
                    "PDF Content",
                    extracted_text,
                    height=300
                )
                text_chunks = split_text(extracted_text)
                embeddings = model.encode(text_chunks)
                st.write("Embedding shape:", embeddings.shape)
                st.write("Total number of chunks:", len(text_chunks))
                question = st.text_input("Ask a question about your PDF")

                if question:
                    question_embedding = model.encode(question)
                    st.write("Question embedding shape:", question_embedding.shape)

                    similarities = util.cos_sim(question_embedding, embeddings)
                    st.write("Similarity scores:", similarities)

                    top_results = torch.topk(similarities, k=3)
                    top_scores = top_results.values[0]
                    top_indices = top_results.indices[0]

                    st.subheader("Most Relevant Chunks")

                    for score, index in zip(top_scores, top_indices):
                        st.write("Similarity:", score.item())
                        st.write(text_chunks[index])

                for i, chunk in enumerate(text_chunks):
                        with st.expander(f"Chunk {i+1}"):
                            st.write(chunk)     

            else:
                st.warning(
                    "No readable text found in this PDF."
                )

    else:
        st.info("Please upload a PDF file to proceed.")

    
st.subheader("Optional Form")

with st.form("study_form"):

    language = st.selectbox(
        "What's your favourite programming language?",
        ["Python", "Java", "C++", "C"]
    )

    semester = st.selectbox(
        "Choose your semester",
        ["1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th"]
    )

    submitted = st.form_submit_button("Save")

if submitted:
    st.success(
        f"Your favourite language is {language} and you're in semester {semester}!"
    )

# AI TUTOR
elif page == "AI Tutor":

    st.title("AI Tutor")
    st.write("Ask questions about your notes.")


# QUIZZES
elif page == "Quizzes":

    st.title("Quizzes")
    st.write("Test your knowledge!")
