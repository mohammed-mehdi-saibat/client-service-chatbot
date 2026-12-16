"""Exercise both services against live vLLM. Run inside the frontend container."""

import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from customer_support.chat_api import ChatError, SupportAPI
from customer_support.chat_config import ChatConfig
from customer_support.conversations import Conversations

PROMPT = "How can I check whether my refund has been processed?"
FOLLOW_UP = "What information should I have ready when contacting them?"


class LiveComposeTests(unittest.TestCase):
    def test_api_stream_and_missing_model(self):
        config = ChatConfig.from_env()
        api = SupportAPI(config)
        self.assertEqual(api.status(), "Connected")
        chunks = list(api.stream([{"role": "user", "content": PROMPT}]))
        self.assertGreater(len(chunks), 1)
        self.assertTrue("".join(chunks).strip())
        missing = SupportAPI(replace(config, model="relay-desk-missing-model"))
        self.assertEqual(missing.status(), "Model unavailable")
        with self.assertRaisesRegex(ChatError, "model is unavailable"):
            list(missing.stream([{"role": "user", "content": PROMPT}]))

    def test_frontend_multiturn_and_restored_history(self):
        configured = Path(os.environ["SUPPORT_CHAT_DB"])
        with TemporaryDirectory(dir=configured.parent) as directory:
            database = Path(directory) / "smoke.sqlite3"
            with patch.dict(os.environ, {"SUPPORT_CHAT_DB": str(database)}):
                app = AppTest.from_file("scripts/support_chat.py", default_timeout=120).run()
                self.assertFalse(app.exception)
                for prompt in (PROMPT, FOLLOW_UP):
                    app.chat_input[0].set_value(prompt).run()
                    self.assertFalse(app.exception)
                    self.assertFalse(app.error)
                store = Conversations(database)
                chat = store.list()[0][0]
                messages = store.get(chat)
                self.assertEqual([message["role"] for message in messages], ["user", "assistant"] * 2)
                self.assertTrue(all(message["content"].strip() for message in messages))
                reopened = AppTest.from_file("scripts/support_chat.py", default_timeout=120).run()
                self.assertFalse(reopened.exception)
                self.assertEqual(len(reopened.chat_message), 4)

    def test_frontend_recovers_from_missing_model(self):
        with TemporaryDirectory() as directory:
            database = str(Path(directory) / "error.sqlite3")
            with patch.dict(os.environ, {"SUPPORT_CHAT_DB": database, "SUPPORT_MODEL": "relay-desk-missing-model"}):
                app = AppTest.from_file("scripts/support_chat.py", default_timeout=120).run()
                app.chat_input[0].set_value(PROMPT).run()
                self.assertFalse(app.exception)
                self.assertIn("configured model is unavailable", app.error[0].value)
            with patch.dict(os.environ, {"SUPPORT_CHAT_DB": database}):
                app = AppTest.from_file("scripts/support_chat.py", default_timeout=120).run()
                next(button for button in app.button if button.label == "Retry response").click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                store = Conversations(Path(database))
                self.assertEqual(len(store.get(store.list()[0][0])), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
