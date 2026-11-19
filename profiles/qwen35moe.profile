# sluice architecture profile for general.architecture = qwen35moe (Qwen3.6-35B-A3B and relatives).
# Data, not code: docs/runbook.md section 12 describes the format, the layers and how to override a value per model.
# Lines are `key = value`; `#` starts a whole-line comment; string values understand \n, \t and \\.

# --- chat template (the GGUF's tokenizer.chat_template, as one user turn with no system prompt)
# prompt = user_prefix + text + user_suffix + assistant_prefix + (think_on | think_off)
chat.user_prefix = <|im_start|>user\n
chat.user_suffix = <|im_end|>\n
chat.assistant_prefix = <|im_start|>assistant\n
# enable_thinking true: an open thinking block. enable_thinking false: an empty, closed one.
chat.think_on = <think>\n
chat.think_off = <think>\n\n</think>\n\n

# interactive mode (-i): the optional system turn before the first user turn, and the end of an assistant turn that follows each reply
chat.system_prefix = <|im_start|>system\n
chat.system_suffix = <|im_end|>\n
chat.assistant_suffix = <|im_end|>\n
# the token that closes a thinking block (looked up by name; interactive mode ends the thinking display at it)
chat.think_close = </think>

# --- end-of-turn tokens, looked up by name in the vocabulary (the GGUF's eos token always ends generation too)
stop_tokens = <|im_end|>, <|endoftext|>

# --- plain defaults (no --preset). The GGUF's general.sampling.* keys override the three sampling values here.
temp = 1.0
top_k = 20
top_p = 0.95
min_p = 0
presence_penalty = 0
draft_max = 0
think = on

# --- presets (-P NAME / --preset NAME): unsloth's recommended settings for this model, MTP drafting and the cache size from the
# power and cache sweep (docs/runbook.md section 11).
[preset coder]
think = on
temp = 0.6
top_p = 0.95
top_k = 20
min_p = 0
presence_penalty = 0
draft_max = 1
cache_mib = 8192

[preset planner]
think = on
temp = 1.0
top_p = 0.95
top_k = 20
min_p = 0
presence_penalty = 0
draft_max = 0
cache_mib = 8192

[preset chat]
think = off
temp = 0.7
top_p = 0.8
top_k = 20
min_p = 0
presence_penalty = 1.5
draft_max = 0
cache_mib = 8192
