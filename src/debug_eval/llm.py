"""Talk to a model server: vLLM (OpenAI-compatible API, http://127.0.0.1:PORT/v1) or Ollama.

Uses only the Python standard library, so no extra packages are needed.
DRY_RUN mode returns a fake answer without any server; it is used to test the pipeline.
"""
import json
import time
import urllib.request


class VLLMClient:
    def __init__(self, base_url, model, temperature=0.0, max_tokens=4096,
                 chat_kwargs=None, reasoning_effort=None, timeout=2400):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.chat_kwargs = chat_kwargs or {}
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout

    def chat(self, messages, reasoning_effort=None):
        """Send one chat request. Returns (answer_text, seconds, usage dict).
        reasoning_effort overrides the client's own setting for this one request."""
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.chat_kwargs:
            body["chat_template_kwargs"] = self.chat_kwargs
        if reasoning_effort or self.reasoning_effort:
            body["reasoning_effort"] = reasoning_effort or self.reasoning_effort
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        start = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        seconds = time.time() - start
        text = data["choices"][0]["message"].get("content") or ""
        return text, seconds, data.get("usage", {})


class OllamaClient:
    """Talk to an Ollama server (http://127.0.0.1:PORT) through its own /api/chat.

    Used for models vLLM can't run on A100s (DeepSeek V4). Thinking is switched off with
    Ollama's own "think": false, and the settings match the vLLM runs (temperature, max tokens).
    """

    def __init__(self, base_url, model, temperature=0.0, max_tokens=4096, num_ctx=16384, timeout=1800):
        self.url = base_url.rstrip("/") + "/api/chat"
        self.model = model
        self.options = {"temperature": temperature, "num_predict": max_tokens, "num_ctx": num_ctx}
        self.timeout = timeout

    def chat(self, messages, **_):
        """Send one chat request. Returns (answer_text, seconds, usage dict like vLLM's)."""
        body = {"model": self.model, "messages": messages, "stream": False,
                "think": False, "options": self.options}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        start = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        seconds = time.time() - start
        text = (data.get("message") or {}).get("content") or ""
        usage = {"completion_tokens": data.get("eval_count"), "prompt_tokens": data.get("prompt_eval_count")}
        return text, seconds, usage


class DryRunClient:
    """Fake client for testing without a GPU: answers with a function you give it."""

    def __init__(self, answer_fn):
        self.answer_fn = answer_fn
        self.model = "dry-run"

    def chat(self, messages, **_):
        return self.answer_fn(messages), 0.0, {}
