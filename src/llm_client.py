import os 
import time
import json
import yaml
from dotenv import load_dotenv
from openai import OpenAI

# .env load karein taaki env: variables resolve ho sakein
load_dotenv(override=True)

def _val(v):
    if isinstance(v, str) and v.startswith("env:"):
        env_name = v[4:]
        val = os.getenv(env_name)
        if val is None:
            raise ValueError(f"evironment variable '{env_name}' .env file is missing!")
        return val
    return v

class LLMClient:
    def __init__(self, path="configs/models.yaml", profile=None, log_path="logs/llm_calls.jsonl"):
        load_dotenv(override=True)
        self.profile = profile or os.getenv("LYRA_PROFILE", "dev")

        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.roles = cfg["roles"]
        self.backend = cfg["profiles"][self.profile] 
        self.embed_cfg = cfg.get("embeddings", {})
        self.log_path = log_path
        self._clients = {}

    def _backend(self, role):
        if role not in self.roles:
            raise ValueError(f"Unknown role: {role}. Available: {list(self.roles)}")

        backend_name = self.roles[role]
        b = {k: _val(v) for k, v in self.backend[backend_name].items()}

        if backend_name not in self._clients:
            self._clients[backend_name] = OpenAI(
                base_url=b["base_url"],
                api_key=b["api_key"],
                timeout=60,
                max_retries=1
            )
        return self._clients[backend_name], b

    def chat(self, role, messages, stream=False, **params):
        client, b = self._backend(role)
        t0 = time.time()

        resp = client.chat.completions.create(
            model = b["model"],
            messages = messages,
            stream = stream,
            **params
        )

        if stream:
            return resp

        self._log(role, b, resp.usage, time.time() - t0)
        content = resp.choices[0].message.content
        return content.strip() if content else ""


    def chat_with_fallback(self, roles, messages, **params):
        """Agar primary role fail ho jaye to next role par fallback karega."""
        last_err = None
        for role in roles:
            try:
                return role, self.chat(role, messages, **params)
            except Exception as e:
                print(f" role : {role}  failed ( {e}), trying fallback")
                last_err = e
        return RuntimeError(f"saare backeng fail ho gaya:  {last_err} ")

    def _log(self, role, b, usage, sec):
        pt = getattr(usage, "prompt_tokens", 0) or 0
        ct = getattr(usage, "completion_tokens", 0) or 0
        cost = (pt * b.get("price_in", 0) + ct * b.get("price_out", 0)) / 1e6

        rec = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "profile":self.profile,
            "role": role,
            "model": b["model"],
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "sec": round(sec, 2),
            "est_cost_usd": round(cost, 6)
        }

        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    
     