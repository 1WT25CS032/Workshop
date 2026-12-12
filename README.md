# Workshop
hello nice to meet you

# GhousiaWomenPower-GPT

A beginner-friendly Streamlit chat app with a ChatGPT-style layout, OpenRouter models, and locally saved conversation history.

## Features

- Start a new chat, reopen a recent conversation, or delete one after confirming.
- Choose GPT-4o mini (`openai/gpt-4o-mini`) or Claude Haiku 5.5 (`anthropic/claude-haiku-5.5`).
- Edit and save the system prompt for the current Streamlit session; enable or disable streamed responses.
- Store each conversation as a JSON file in `chats/`. History reloads after a page refresh.
- Read the OpenRouter API key from `.streamlit/secrets.toml` or the `OPENROUTER_API_KEY` environment variable.
- Use Streamlit's built-in theme menu to switch between light and dark appearance.

## Run locally

From the project directory, create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Add your OpenRouter key to `.streamlit/secrets.toml` (this file is ignored by Git):

```toml
OPENROUTER_API_KEY = "paste-your-key-here"
```

Alternatively, set `OPENROUTER_API_KEY` in the environment. Start the app:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

## Deployment and privacy

The app has no user accounts or database. Anyone using the same deployment can see and delete the same saved chats. Conversation files live on the app server, are excluded from Git, and may not survive restarts or redeployments on Streamlit Community Cloud. Do not use this starter app for private or important conversations. Configure the API key in the Streamlit Community Cloud app's Secrets settings; never commit it.
