from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from customer_support.chat_api import ChatError, SupportAPI
from customer_support.chat_config import ChatConfig
from customer_support.conversations import Conversations


class ChatTests(unittest.TestCase):
    def test_storage_persistence_and_stale_write(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "chat.sqlite3"
            store = Conversations(path)
            chat = store.create("Where is my order?")
            before = store.get(chat)
            self.assertTrue(store.append(chat, before, "assistant", "Check your tracking link."))
            self.assertFalse(store.append(chat, before, "assistant", "Stale completion."))
            reopened = Conversations(path)
            self.assertEqual(reopened.get(chat)[-1]["role"], "assistant")
            reopened.rename(chat, "Shipping")
            self.assertEqual(reopened.list(), [(chat, "Shipping")])
            reopened.delete(chat)
            self.assertFalse(reopened.get(chat))

    def test_stream_passes_history_and_decoding(self):
        messages = [{"role": "user", "content": "Refund status?"},
                    {"role": "assistant", "content": "Check your account."},
                    {"role": "user", "content": "Where in my account?"}]
        stream = BytesIO(b'data: {"choices":[{"delta":{"content":"Order"}}]}\n'
                         b'data: {"choices":[{"delta":{"content":" history."}}]}\n'
                         b'data: [DONE]\n')
        with patch("customer_support.chat_api.urlopen", return_value=stream) as request:
            self.assertEqual(list(SupportAPI(ChatConfig()).stream(messages)), ["Order", " history."])
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][1:], messages)
        self.assertEqual(payload["model"], "support-qlora")
        self.assertEqual(payload["max_tokens"], 256)
        self.assertTrue(payload["stream"])

    def test_interrupted_stream_and_missing_model(self):
        with patch("customer_support.chat_api.urlopen", return_value=BytesIO(b"")):
            with self.assertRaisesRegex(ChatError, "ended early"):
                list(SupportAPI(ChatConfig()).stream([]))
        error = HTTPError("", 404, "", {}, None)
        with patch("customer_support.chat_api.urlopen", side_effect=error):
            with self.assertRaisesRegex(ChatError, "model is unavailable"):
                list(SupportAPI(ChatConfig()).stream([]))
        with patch("customer_support.chat_api.urlopen", side_effect=TimeoutError):
            with self.assertRaisesRegex(ChatError, "timed out"):
                list(SupportAPI(ChatConfig()).stream([]))

    def test_invalid_endpoint_configuration(self):
        with patch.dict("os.environ", {"SUPPORT_API_URL": "file:///private"}):
            with self.assertRaises(ValueError):
                ChatConfig.from_env()
