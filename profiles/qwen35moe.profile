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

# --- tool calling (src/tools.c, docs/dev/tools-calling.md): the GGUF chat template's XML-style form.
# The system turn of the first message is system_prefix + system_head + one item_prefix + JSON per tool + system_tail (+ system_join + the system prompt) + system_suffix.
# The model's call is call_open function_open NAME name_end (param_open NAME name_end \nVALUE\n param_close)* function_close call_close; the results go back in one user turn:
# response_turn, then response_open + result + response_close for each result, then chat.user_suffix.
tool.supported = on
tool.system_head = # Tools\n\nYou have access to the following functions:\n\n<tools>
tool.item_prefix = \n
tool.system_tail = \n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>
tool.system_join = \n\n
tool.call_open = <tool_call>
tool.call_close = </tool_call>
tool.function_open = <function=
tool.function_close = </function>
tool.param_open = <parameter=
tool.param_close = </parameter>
tool.name_end = >
tool.response_turn = <|im_start|>user
tool.response_open = \n<tool_response>\n
tool.response_close = \n</tool_response>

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
cache_mib = 8192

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
