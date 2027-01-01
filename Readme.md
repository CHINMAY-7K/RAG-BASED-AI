# RAG-Based AI Teaching Assistant

An AI-powered Retrieval-Augmented Generation (RAG) system that allows users to ask questions about educational video content and receive context-aware answers using locally hosted Large Language Models (LLMs).

The system converts educational videos into structured text, generates embeddings, retrieves relevant information, and uses an LLM to generate answers based on the available course content.

## Features

- Video-to-audio conversion
- Audio-to-text transcription
- JSON-based transcript processing
- Text preprocessing and chunk preparation
- Embedding generation using BGE-M3
- Semantic similarity-based retrieval
- Context-aware answer generation using Ollama
- Local LLM inference

## Project Architecture

```text
Educational Videos
       |
       v
Video to Audio
(video_to_mp3.py)
       |
       v
Audio to JSON
(mp3_to_json.py)
       |
       v
JSON Preprocessing
(preprocess_json.py)
       |
       v
Text Processing & Retrieval
(process_incoming.py)
       |
       v
Embedding Generation
(BGE-M3)
       |
       v
Semantic Retrieval
       |
       v
Relevant Context
       |
       v
Ollama LLM
       |
       v
AI-Generated Answer
```

## Project Structure

```text
RAG-BASED-AI/
│
├── videos/
│
├── audios/
│
├── jsons/
│
├── video_to_mp3.py
├── mp3_to_json.py
├── preprocess_json.py
├── process_incoming.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

Generated audio, JSON, and embedding files are excluded from GitHub where appropriate.

## Technologies Used

- Python
- Ollama
- BGE-M3 Embedding Model
- Large Language Models (LLMs)
- NumPy
- Pandas
- Scikit-learn
- Joblib
- Requests
- FFmpeg

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/CHINMAY-7K/RAG-BASED-AI.git
cd RAG-BASED-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Configure Ollama

Install Ollama and download the required embedding model:

```bash
ollama pull bge-m3
```

Make sure the Ollama service is running locally.

## Execution Workflow

Run the Python scripts in the following order:

**Step 1: Video to Audio Conversion**

```bash
python video_to_mp3.py
```

Converts educational video files into MP3 audio files.

**Step 2: Audio to JSON Conversion**

```bash
python mp3_to_json.py
```

Processes audio files and generates structured JSON transcripts.

**Step 3: JSON Preprocessing**

```bash
python preprocess_json.py
```

Prepares the generated JSON transcript data for subsequent retrieval processing.

**Step 4: Question Answering and Retrieval**

```bash
python process_incoming.py
```

Accepts user questions, retrieves relevant information from the processed course content, and generates answers using the configured LLM.

## How It Works

1. Educational videos are converted into audio.
2. Audio content is transcribed into structured JSON.
3. Transcript data is preprocessed.
4. Text is converted into vector embeddings.
5. User questions are compared with stored content using semantic similarity.
6. Relevant context is retrieved.
7. The retrieved context is supplied to the LLM.
8. The model generates an answer based on the retrieved educational content.

## Applications

- AI-powered educational assistants
- Course-video question answering
- Online learning support
- Educational content retrieval
- Video-based knowledge assistants

## Future Improvements

- Timestamp-based answer retrieval
- Improved semantic search
- Multiple course support
- Web-based user interface
- Conversation history
- Better response accuracy and evaluation

**Chinmay Deepak Kelkar**

B.Tech – Artificial Intelligence and Data Science

GitHub: [CHINMAY-7K](https://github.com/CHINMAY-7K)

---

*This project demonstrates the practical implementation of Retrieval-Augmented Generation using educational video content, embedding models, semantic retrieval, and locally hosted LLMs.*
