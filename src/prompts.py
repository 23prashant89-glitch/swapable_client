import yaml

def load_prompt(name: str, base_dir="./configs/prompts") -> dict:
    with open(f"{base_dir}/{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)

def build_messages(prompt_cfg: dict, **kwargs) -> list[dict]:
    msgs = [{"role": "system", "content":prompt_cfg["system"].strip()}]

    for shot in prompt_cfg.get("few_shot", []):
        msgs.append({"role": "user", "content": shot["user"]})
        msgs.append({"role": "assistant", "content": shot["assistant"]})

    user_text = prompt_cfg["user_template"].format(**kwargs).strip()
    msgs.append({"role": "user", "content": user_text})
    return msgs


