# AI Content Creation Team (Multi-Agent System)

A multi-agent system built with LangChain and LangGraph that collaborates to research, write, edit, and publish articles.

## Prerequisites

- Python 3.12+
- A Groq API Key (already configured in `.env`)

## Setup

The dependencies are already installed in the virtual environment (`venv`).

## How to Run

1.  **Activate the virtual environment**:
    ```bash
    source venv/bin/activate
    ```

2.  **Run the application**:
    ```bash
    python multi_agent_system.py
    ```

3.  **Follow the prompt**:
    Enter a topic when prompted, and the agents will start collaborating to generate your article.

## Project Structure

- `multi_agent_system.py`: The main logic containing agent definitions and the LangGraph workflow.
- `.env`: Environment variables (API keys).
- `venv/`: Python virtual environment containing required packages.
