# StudyMate AI

An AI-powered study assistant designed to help students organise their learning, understand study materials, and test their knowledge.

## About the Project

StudyMate AI is a student-focused learning application built using Python and Streamlit.

The goal is to create a platform where students can upload their notes, interact with learning materials, generate summaries, and practise through AI-powered quizzes.

## Tech Stack

- Python
- Streamlit
- PyPDF

## Features Implemented

- Interactive dashboard
- Sidebar navigation
- Student name management using Streamlit session state
- Study preferences form
- Multiple PDF uploads
- PDF text extraction using PyPDF
- Extracted text display
- Basic handling of PDFs without extractable text

## Upcoming Features

- Text chunking
- AI-powered PDF summarisation
- Embeddings and vector database
- Retrieval-Augmented Generation (RAG)
- AI Tutor for answering questions from uploaded notes
- Automatic quiz and MCQ generation
- Handwritten document recognition using OCR

## Run Locally

1. Clone the repository:

   `git clone https://github.com/LPDeer/StudyMate-AI.git`

2. Navigate into the project:

   `cd StudyMate-AI`

3. Create and activate a virtual environment.

4. Install dependencies:

   `pip install -r requirements.txt`

5. Run the application:

   `streamlit run app.py`

## Project Status

Currently under active development.

This project is being developed incrementally, with a focus on understanding the technologies and implementation behind each feature.