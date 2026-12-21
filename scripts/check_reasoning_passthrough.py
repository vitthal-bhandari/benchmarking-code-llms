#!/usr/bin/env python3
"""Does the model's past reasoning actually leave our agent? No GPU needed (runs on a login node).

  source agent-venv/bin/activate && PASS_REASONING=1 python scripts/check_reasoning_passthrough.py

Starts a tiny fake chat server on localhost that records the request body, sends one conversation through
litellm exactly as the agent does (hosted_vllm, via memory_agent._with_reasoning), and reports which
reasoning fields reached the server. vLLM 0.21 reads only `reasoning`, so that is the one that must arrive.
"""
import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
    os.environ.pop(k, None)
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
import litellm  # noqa: E402
import memory_agent as ma  # noqa: E402

seen = {}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": "ok"}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a):
        pass


srv = HTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
msgs = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "task"},
    {"role": "assistant", "content": None, "reasoning_content": "MY EARLIER THOUGHT",
     "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "a.py"},
]
litellm.completion(model="hosted_vllm/m", api_base=f"http://127.0.0.1:{srv.server_port}/v1", api_key="x",
                   messages=ma._with_reasoning(msgs), tools=[ma.BASH_TOOL])
a = next(m for m in seen["body"]["messages"] if m.get("role") == "assistant")
print(f"PASS_REASONING={int(ma.PASS_REASONING)}  litellm {getattr(litellm, '__version__', '?')}")
print("assistant fields that reached the server:", sorted(a))
ok = a.get("reasoning") == "MY EARLIER THOUGHT"
print("RESULT:", "reasoning arrives as `reasoning` (vLLM will show it)" if ok
      else "reasoning does NOT arrive as `reasoning` (vLLM will drop it)")
sys.exit(0 if ok == ma.PASS_REASONING else 1)
