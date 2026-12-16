"""Local Streamlit interface for the customer-support API."""

from base64 import b64encode
from pathlib import Path
import sqlite3

import streamlit as st
import streamlit.components.v1 as components

from customer_support.chat_api import ChatError, SupportAPI
from customer_support.chat_config import ChatConfig
from customer_support.conversations import Conversations

SUGGESTIONS = {
    "Track an order": "How can I check where my order is?",
    "Check a refund": "How can I check whether my refund has been processed?",
    "Card charge help": "I see a duplicate card charge. What should I do?",
    "Return an item": "How do I return an item I bought online?",
}
SUGGESTION_ICONS = ("local_shipping", "account_balance_wallet", "credit_card", "inventory_2")
BRAND = '<span class="desk-mark" aria-hidden="true"><i></i><i></i></span>'


def copy_response(content):
    encoded = b64encode(content.encode()).decode()
    components.html(f'''
        <style>
          body {{ margin: 0; font: 12px system-ui; }}
          button {{ color: #aebeb7; background: transparent; border: 1px solid #34433d;
                    border-radius: 8px; padding: 5px 9px; cursor: pointer; }}
          button:hover {{ color: #b8f6da; background: #20332b; }}
        </style>
        <button type="button">Copy response</button>
        <script>
          const button = document.querySelector("button");
          button.onclick = async () => {{
            const text = new TextDecoder().decode(Uint8Array.from(atob("{encoded}"), c => c.charCodeAt(0)));
            try {{
              await navigator.clipboard.writeText(text);
              button.textContent = "Copied";
            }} catch {{
              const field = document.createElement("textarea");
              field.value = text;
              document.body.append(field);
              field.select();
              button.textContent = document.execCommand("copy") ? "Copied" : "Press Ctrl+C";
              if (button.textContent === "Copied") field.remove();
            }}
          }};
        </script>
    ''', height=30, tab_index=0)


@st.cache_data(ttl=15, show_spinner=False)
def connection_status(config):
    return SupportAPI(config).status()


def sidebar(store, config):
    with st.sidebar:
        st.html(f'<div class="desk-brand desk-sidebar-brand">{BRAND}<strong>Relay Desk</strong></div>')
        status = connection_status(config)
        css = " connected" if status == "Connected" else ""
        st.html(f'<div class="desk-connection{css}" role="status">{status}</div>')
        if st.button("New chat", icon=":material/add:", width="stretch", key="new-chat"):
            st.session_state.chat = None
            st.rerun()
        st.caption("Conversation history")
        for chat, title in store.list():
            selected = chat == st.session_state.chat
            if st.button(title, key=f"open-{chat}", type="primary" if selected else "tertiary",
                         icon=":material/chat_bubble_outline:", width="stretch"):
                st.session_state.chat = chat
                st.rerun()
            if selected:
                with st.expander("Manage conversation"):
                    with st.form(f"rename-{chat}"):
                        new_title = st.text_input("Conversation name", title, max_chars=70)
                        if st.form_submit_button("Rename", disabled=False) and new_title.strip():
                            store.rename(chat, new_title)
                            st.rerun()
                    confirm = st.checkbox("Confirm deletion", key=f"confirm-{chat}")
                    if st.button("Delete conversation", key=f"delete-{chat}", disabled=not confirm):
                        store.delete(chat)
                        st.session_state.chat = None
                        st.rerun()
        with st.container(key="sidebar-credit"):
            st.html('<div class="desk-credit">Made by '
                    '<a href="https://mehdi-saibat.vercel.app/">Mohammed Mehdi Saibat</a></div>')


def generate(config, store, chat, messages):
    with st.chat_message("assistant", avatar=":material/support_agent:"):
        waiting = st.empty()
        waiting.html('<div class="desk-waiting" role="status">Preparing your reply</div>')

        def chunks():
            for chunk in SupportAPI(config).stream(messages):
                waiting.empty()
                yield chunk

        try:
            response = st.write_stream(chunks(), cursor="â–")
        except ChatError as error:
            waiting.empty()
            st.error(str(error))
            return
    if not store.append(chat, messages, "assistant", response):
        st.warning("This conversation changed in another tab. Reopen it to continue.")
        return
    st.rerun()


def main():
    st.set_page_config(page_title="Relay Desk", layout="wide", initial_sidebar_state="auto")
    st.html(Path(__file__).with_name("support_chat.css"))
    try:
        config = ChatConfig.from_env()
        store = Conversations(config.database)
    except (ValueError, sqlite3.Error, OSError):
        st.error("Relay Desk could not open its settings or conversation database.")
        return

    if "chat" not in st.session_state:
        chats = store.list()
        st.session_state.chat = chats[0][0] if chats else None
    sidebar(store, config)
    chat = st.session_state.chat
    messages = store.get(chat)
    suggested = None
    submitted = None
    if not messages:
        st.html(f'''
            <section class="desk-welcome">
              {BRAND}
              <h1>How can we help?</h1>
              <p>Get help with orders, refunds, deliveries, and payments.</p>
            </section>
        ''')
        with st.container(key="welcome-composer"):
            submitted = st.chat_input("Message Relay Desk", max_chars=2000)
        with st.container(key="suggestions"):
            columns = st.columns(4)
            for index, (label, text) in enumerate(SUGGESTIONS.items()):
                if columns[index].button(label, icon=f":material/{SUGGESTION_ICONS[index]}:", width="stretch"):
                    suggested = text
        recent = store.list()[:3]
        if recent:
            with st.container(key="recent"):
                st.caption("Recent conversations")
                for recent_chat, title in recent:
                    if st.button(title, key=f"recent-{recent_chat}", icon=":material/chat_bubble_outline:", width="stretch"):
                        st.session_state.chat = recent_chat
                        st.rerun()

    for message in messages:
        is_user = message["role"] == "user"
        avatar = ":material/person:" if is_user else ":material/support_agent:"
        with st.chat_message(message["role"], avatar=avatar):
            if is_user:
                st.text(message["content"])
            else:
                st.markdown(message["content"])
                copy_response(message["content"])

    pending = bool(messages and messages[-1]["role"] == "user")
    retry = pending and st.button("Retry response", icon=":material/refresh:")
    if messages:
        submitted = st.chat_input("Message Relay Desk", max_chars=2000, disabled=pending)
    prompt = (suggested or submitted or "").strip()
    if prompt:
        if chat is None or not messages:
            chat = store.create(prompt)
            st.session_state.chat = chat
        elif not store.append(chat, messages, "user", prompt):
            st.warning("This conversation changed in another tab. Reopen it to continue.")
            return
        messages = store.get(chat)
        with st.chat_message("user", avatar=":material/person:"):
            st.text(prompt)
        generate(config, store, chat, messages)
    elif retry:
        generate(config, store, chat, messages)


if __name__ == "__main__":
    main()
