import html
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import requests
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
CHATS_DIR = APP_DIR / "chats"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
MODELS = {
    "GPT-4o mini": "openai/gpt-4o-mini",
    "Claude Haiku 5.5": "anthropic/claude-haiku-5.5",
}


class OpenRouterError(Exception):
    pass


def get_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("OPENROUTER_API_KEY", "")).strip()
    except (FileNotFoundError, RuntimeError):
        return ""


def conversation_path(chat_id: str) -> Path:
    try:
        uuid.UUID(hex=chat_id)
    except (ValueError, AttributeError) as error:
        raise ValueError("Invalid conversation ID.") from error
    return CHATS_DIR / (chat_id + ".json")


def save_conversation(chat_id: str, messages: list[dict[str, str]]) -> None:
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    title = next(
        (message["content"].strip().splitlines()[0][:60]
         for message in messages if message["role"] == "user"),
        "New chat",
    )
    conversation = {
        "id": chat_id,
        "title": title,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "messages": messages,
    }
    path = conversation_path(chat_id)
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(conversation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def load_conversation(chat_id: str) -> list[dict[str, str]]:
    path = conversation_path(chat_id)
    data = json.loads(path.read_text(encoding="utf-8"))
    messages = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(messages, list):
        raise ValueError("Conversation file has an invalid format.")

    validated_messages = []
    for message in messages:
        if (
            not isinstance(message, dict)
            or message.get("role") not in ("user", "assistant")
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError("Conversation file contains an invalid message.")
        validated_messages.append(
            {"role": message["role"], "content": message["content"]}
        )
    return validated_messages


def list_conversations() -> tuple[list[dict[str, str]], list[str]]:
    if not CHATS_DIR.exists():
        return [], []

    conversations = []
    errors = []
    for path in CHATS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            chat_id = str(data["id"])
            conversation_path(chat_id)
            if path.name != chat_id + ".json":
                raise ValueError("Conversation filename does not match its ID.")
            title = data.get("title", "New chat")
            conversations.append(
                {"id": chat_id, "title": title if isinstance(title, str) else "New chat"}
            )
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            errors.append(f"{path.name}: {error}")
    conversations.sort(
        key=lambda item: conversation_path(item["id"]).stat().st_mtime,
        reverse=True,
    )
    return conversations, errors


def delete_conversation(chat_id: str) -> None:
    conversation_path(chat_id).unlink(missing_ok=True)


def _raise_for_response(response: requests.Response) -> None:
    if response.ok:
        return
    details = response.text[:1000].strip()
    message = f"OpenRouter returned HTTP {response.status_code}."
    if details:
        message += f" {details}"
    raise OpenRouterError(message)


def completion_chunks(
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    streaming: bool,
) -> Iterator[str]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Title": "GhousiaWomenPower-GPT",
    }
    referer = os.environ.get("OPENROUTER_SITE_URL", "").strip()
    if referer:
        headers["HTTP-Referer"] = referer
    payload = {"model": model, "messages": messages, "stream": streaming}

    try:
        with requests.post(
            OPENROUTER_URL,
            headers=headers,
            json=payload,
            stream=streaming,
            timeout=(15, 120),
        ) as response:
            _raise_for_response(response)
            if streaming:
                received_text = False
                for raw_line in response.iter_lines(decode_unicode=True):
                    line = (
                        raw_line.decode("utf-8")
                        if isinstance(raw_line, bytes)
                        else raw_line
                    )
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError as error:
                        raise OpenRouterError(
                            "OpenRouter sent an invalid streaming response."
                        ) from error
                    if not isinstance(event, dict):
                        raise OpenRouterError(
                            "OpenRouter sent an invalid streaming response."
                        )
                    if event.get("error"):
                        raise OpenRouterError(str(event["error"]))
                    choices = event.get("choices", [])
                    if choices:
                        if not isinstance(choices, list) or not isinstance(
                            choices[0], dict
                        ):
                            raise OpenRouterError(
                                "OpenRouter sent an invalid streaming response."
                            )
                        delta = choices[0].get("delta", {})
                        if not isinstance(delta, dict):
                            raise OpenRouterError(
                                "OpenRouter sent an invalid streaming response."
                            )
                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            received_text = True
                            yield content
                if not received_text:
                    raise OpenRouterError("OpenRouter returned an empty response.")
            else:
                try:
                    result = response.json()
                    content = result["choices"][0]["message"]["content"]
                except (ValueError, KeyError, IndexError, TypeError) as error:
                    raise OpenRouterError(
                        "OpenRouter returned an invalid chat completion."
                    ) from error
                if not isinstance(content, str) or not content:
                    raise OpenRouterError("OpenRouter returned an empty response.")
                yield content
    except requests.RequestException as error:
        raise OpenRouterError(f"Could not reach OpenRouter: {error}") from error


def render_user_message(content: str) -> None:
    escaped_content = html.escape(content).replace("\n", "<br>")
    st.markdown(
        f'<div class="user-message-row"><div class="user-message-bubble">'
        f"{escaped_content}</div></div>",
        unsafe_allow_html=True,
    )


def start_new_chat() -> None:
    st.session_state.active_chat_id = uuid.uuid4().hex
    st.session_state.messages = []
    st.session_state.pending_delete_id = None


st.set_page_config(page_title="GhousiaWomenPower-GPT", page_icon="💬", layout="centered")
st.markdown(
    """
    <style>
    .block-container { max-width: 900px; padding-top: 2rem; }
    div[data-testid="stChatMessage"] > div:first-child { display: none; }
    div[data-testid="stChatMessage"] { gap: 0; }
    .user-message-row { display: flex; justify-content: flex-end; margin: 0.6rem 0 1rem; }
    .user-message-bubble {
        background: var(--secondary-background-color);
        color: var(--text-color);
        border-radius: 1.25rem;
        padding: 0.7rem 1rem;
        max-width: min(78%, 42rem);
        overflow-wrap: anywhere;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("active_chat_id", uuid.uuid4().hex)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("system_prompt", DEFAULT_SYSTEM_PROMPT)
st.session_state.setdefault("system_prompt_draft", st.session_state.system_prompt)
st.session_state.setdefault("model_label", "GPT-4o mini")
st.session_state.setdefault("streaming", True)
st.session_state.setdefault("pending_delete_id", None)

with st.sidebar:
    st.title("Chats")
    if st.button("＋ New chat", use_container_width=True):
        start_new_chat()
        st.rerun()

    st.divider()
    st.caption("RECENTS")
    recent_chats, history_errors = list_conversations()
    for error in history_errors:
        st.warning(f"Could not read a saved chat: {error}")

    for chat in recent_chats:
        row = st.columns([0.78, 0.22], gap="small")
        if row[0].button(
            chat["title"] or "New chat",
            key=f"open-{chat['id']}",
            type="primary" if chat["id"] == st.session_state.active_chat_id else "secondary",
            use_container_width=True,
        ):
            try:
                st.session_state.messages = load_conversation(chat["id"])
                st.session_state.active_chat_id = chat["id"]
                st.session_state.pending_delete_id = None
                st.rerun()
            except (OSError, ValueError, json.JSONDecodeError) as error:
                st.error(f"Could not open this chat: {error}")
        if row[1].button("×", key=f"delete-{chat['id']}", help="Delete this chat"):
            st.session_state.pending_delete_id = chat["id"]
            st.rerun()

    pending_delete_id = st.session_state.pending_delete_id
    if pending_delete_id:
        pending_chat = next(
            (chat for chat in recent_chats if chat["id"] == pending_delete_id), None
        )
        if pending_chat:
            st.warning(f'Delete "{pending_chat["title"]}"? This cannot be undone.')
            confirm_col, cancel_col = st.columns(2)
            if confirm_col.button("Delete", key="confirm-delete", type="primary"):
                try:
                    delete_conversation(pending_delete_id)
                    if st.session_state.active_chat_id == pending_delete_id:
                        start_new_chat()
                    else:
                        st.session_state.pending_delete_id = None
                    st.rerun()
                except OSError as error:
                    st.error(f"Could not delete the chat: {error}")
            if cancel_col.button("Cancel", key="cancel-delete"):
                st.session_state.pending_delete_id = None
                st.rerun()

    st.divider()
    st.subheader("Settings")
    model_labels = list(MODELS)
    st.session_state.model_label = st.selectbox(
        "Model",
        model_labels,
        index=model_labels.index(st.session_state.model_label),
    )
    st.session_state.streaming = st.checkbox(
        "Stream responses", value=st.session_state.streaming
    )
    st.text_area("System prompt", key="system_prompt_draft", height=120)
    if st.button("Save prompt", use_container_width=True):
        st.session_state.system_prompt = st.session_state.system_prompt_draft.strip()
        st.success("System prompt saved for this session.")

    if get_api_key():
        st.caption("OpenRouter API key is configured.")
    else:
        st.info(
            "Add `OPENROUTER_API_KEY` to `.streamlit/secrets.toml` "
            "or your environment before sending a message."
        )

st.title("GhousiaWomenPower-GPT")
st.caption("A simple, private-to-this-server chat workspace.")

for message in st.session_state.messages:
    if message["role"] == "user":
        render_user_message(message["content"])
    else:
        with st.chat_message("assistant"):
            st.markdown(message["content"])

prompt = st.chat_input("Message GhousiaWomenPower-GPT")
if prompt:
    api_key = get_api_key()
    if not api_key:
        st.error(
            "OpenRouter API key is missing. Configure it in "
            "`.streamlit/secrets.toml` or the `OPENROUTER_API_KEY` environment variable."
        )
    else:
        user_message = {"role": "user", "content": prompt}
        st.session_state.messages.append(user_message)
        render_user_message(prompt)
        try:
            save_conversation(
                st.session_state.active_chat_id, st.session_state.messages
            )
            request_messages = [
                {"role": "system", "content": st.session_state.system_prompt},
                *st.session_state.messages,
            ]
            with st.chat_message("assistant"):
                answer = st.write_stream(
                    completion_chunks(
                        api_key,
                        MODELS[st.session_state.model_label],
                        request_messages,
                        st.session_state.streaming,
                    )
                )
            if not isinstance(answer, str) or not answer:
                raise OpenRouterError("OpenRouter returned an empty response.")
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )
            save_conversation(
                st.session_state.active_chat_id, st.session_state.messages
            )
        except (OpenRouterError, OSError) as error:
            st.error(str(error))
