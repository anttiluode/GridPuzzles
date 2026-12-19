"""The thinker: frozen Qwen3-1.7B writing code, or a mock that only exists to test the plumbing."""
import random
import re
import time

SYSTEM = ("You write short Python functions that transform grids. A grid is a list of lists of ints 0-9, "
          "0 is the background. You may use numpy as np.")


class Qwen:
    def __init__(self, name="Qwen/Qwen3-1.7B", device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(self.device).eval()
        gpu = torch.cuda.get_device_name(0) if self.device == "cuda" else ""
        self.describe = f"{name} on {self.device} {gpu}".strip()

    def _chat(self, user):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def generate(self, prompt, k=4, max_new=384, seed=0, temperature=0.7, task=None):
        torch = self.torch
        torch.manual_seed(seed)
        ids = self.tok(self._chat(prompt), return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**ids, do_sample=True, temperature=temperature, top_p=0.95, top_k=20,
                                      max_new_tokens=max_new, num_return_sequences=k,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        gen = out[:, ids["input_ids"].shape[1]:]
        res = []
        for row in gen:
            n = int((row != (self.tok.pad_token_id or self.tok.eos_token_id)).sum())
            res.append((self.tok.decode(row, skip_special_tokens=True), n))
        return res

    def name(self, src, fallback):
        prompt = ("Here is a grid function:\n```python\n" + src + "\n```\nGive it a short snake_case name and a "
                  "one-line description of what it does to a grid. Answer in exactly this form:\n"
                  "name: <snake_case_name>\ndoc: <one line>")
        text, _ = self.generate(prompt, k=1, max_new=48, seed=1, temperature=0.3)[0]
        m = re.search(r"name:\s*([a-z][a-z0-9_]{2,40})", text)
        d = re.search(r"doc:\s*(.+)", text)
        return (m.group(1) if m else fallback), (d.group(1).strip()[:120] if d else "")


# ---------------------------------------------------------------- mock (plumbing only)

_MOCK = {
    "flip_lr": ("mirror_columns", "def mirror_columns(g):\n    \"\"\"Reverse each row.\"\"\"\n    return [r[::-1] for r in g]"),
    "flip_ud": ("upside_down", "def upside_down(g):\n    \"\"\"Reverse the row order.\"\"\"\n    return g[::-1]"),
    "rot90": ("turn_right", "def turn_right(g):\n    \"\"\"Rotate clockwise.\"\"\"\n    return np.rot90(np.array(g), -1).tolist()"),
    "rot180": ("half_turn", "def half_turn(g):\n    \"\"\"Rotate 180 degrees.\"\"\"\n    return [r[::-1] for r in g[::-1]]"),
    "transpose": ("swap_axes", "def swap_axes(g):\n    \"\"\"Transpose.\"\"\"\n    return [list(r) for r in zip(*g)]"),
    "gravity": ("drop_down", "def drop_down(g):\n    \"\"\"Coloured cells fall down.\"\"\"\n    a = np.array(g)\n    o = np.zeros_like(a)\n    for c in range(a.shape[1]):\n        v = [x for x in a[:, c] if x]\n        if v:\n            o[len(a) - len(v):, c] = v\n    return o.tolist()"),
    "crop": ("cut_to_content", "def cut_to_content(g):\n    \"\"\"Crop to the coloured cells.\"\"\"\n    a = np.array(g)\n    ys, xs = np.nonzero(a)\n    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1].tolist()"),
    "scale2": ("double_size", "def double_size(g):\n    \"\"\"Each cell becomes 2x2.\"\"\"\n    return np.kron(np.array(g), np.ones((2, 2), int)).tolist()"),
    "tile2": ("repeat_2x2", "def repeat_2x2(g):\n    \"\"\"Tile 2 by 2.\"\"\"\n    return np.tile(np.array(g), (2, 2)).tolist()"),
    "mirror": ("add_mirror", "def add_mirror(g):\n    \"\"\"Append the mirror image on the right.\"\"\"\n    return [r + r[::-1] for r in g]"),
}


class Mock:
    """Writes correct code with probability p, wrong code otherwise. It knows the hidden program, so it is only a
    plumbing check: it shows that solutions run, tools are kept, merged, chunked and pruned, and the report renders.
    Its numbers say nothing about Qwen."""
    describe = "mock thinker (plumbing check only)"

    def __init__(self, p=0.5):
        self.p = p

    def generate(self, prompt, k=4, max_new=384, seed=0, temperature=0.7, task=None):
        rng = random.Random(seed)
        res = []
        for _ in range(k):
            if task is None or rng.random() > self.p:
                res.append(("```python\ndef solve(g):\n    return g[::-1]\n```", 20))
                continue
            helpers, body = [], "g"
            for name, params in task["prog"]:
                if name in _MOCK:
                    fn, src = _MOCK[name]
                    if f"- {fn}(" not in prompt:
                        helpers.append(src)
                    body = f"{fn}({body})"
                else:
                    body = f"_param_{name}({body}, {', '.join(map(str, params))})"
                    helpers.append({
                        "recolor": "def _param_recolor(g, a, b):\n    return [[b if v == a else v for v in r] for r in g]",
                        "swap": "def _param_swap(g, a, b):\n    return [[b if v == a else a if v == b else v for v in r] for r in g]",
                        "keep": "def _param_keep(g, a):\n    return [[v if v == a else 0 for v in r] for r in g]",
                        "border": "def _param_border(g, c):\n    a = np.array(g)\n    a[0, :] = c\n    a[-1, :] = c\n    a[:, 0] = c\n    a[:, -1] = c\n    return a.tolist()",
                    }[name].replace("_param_", "param_"))
                    body = body.replace("_param_", "param_")
            code = "\n\n".join(dict.fromkeys(helpers)) + f"\n\ndef solve(g):\n    return {body}\n"
            res.append(("```python\n" + code + "```", 80 + 20 * len(helpers)))
        time.sleep(0)
        return res

    def name(self, src, fallback):
        return fallback, "whole solution (mock name)"
