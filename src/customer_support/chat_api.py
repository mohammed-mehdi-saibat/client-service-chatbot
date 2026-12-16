import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

SYSTEM = (
    "You are a customer support assistant. Give clear, concise steps. "
    "You cannot access accounts, check live order or payment status, or take actions. "
    "Never invent policies, tracking updates, refund approval, payment results, or delivery dates. "
    "If facts are missing, say so and direct the customer to the official support channel. "
    "Never ask for passwords or full payment card details."
)


class ChatError(RuntimeError):
    pass


class SupportAPI:
    def __init__(self, config):
        self.config = config

    def _request(self, path, payload=None, timeout=None):
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        data = None if payload is None else json.dumps(payload).encode()
        return urlopen(Request(self.config.url + path, data, headers), timeout=timeout or self.config.timeout)

    def status(self):
        try:
            with self._request("/models", timeout=2) as response:
                models = json.load(response)["data"]
            return "Connected" if any(item["id"] == self.config.model for item in models) else "Model unavailable"
        except (OSError, ValueError, TypeError, KeyError):
            return "Service offline"

    def stream(self, messages):
        history = messages[-(2 * self.config.history_turns + 1):]
        payload = {
            "model": self.config.model,
            "messages": [{"role": "system", "content": SYSTEM}, *history],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stop_token_ids": [151645, 151643],
            "stream": True,
        }
        received = False
        try:
            with self._request("/chat/completions", payload) as response:
                for line in response:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        if received:
                            return
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise ChatError("The service interrupted its reply. Try again.")
                    for choice in event.get("choices", []):
                        content = choice.get("delta", {}).get("content")
                        if content:
                            received = True
                            yield content
        except HTTPError as error:
            error.close()
            if error.code == 404:
                raise ChatError("The configured model is unavailable.") from error
            if error.code in (400, 413, 422):
                raise ChatError("The service rejected this request. Try a shorter message or start a new chat.") from error
            raise ChatError("The support service could not answer. Check its configuration and try again.") from error
        except (TimeoutError, URLError) as error:
            raise ChatError("The support service is unreachable or timed out. Try again.") from error
        except (OSError, ValueError, TypeError, AttributeError) as error:
            raise ChatError("The reply was interrupted. Try again.") from error
        raise ChatError("The reply ended early. Try again.")
