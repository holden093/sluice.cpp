# sluice architecture profile for general.architecture = qwen4exp (Qwen4-35B-A3B and relatives).
# Data, not code: docs/runbook/settings.md describes the format. The values follow the chat template stored in the GGUF and Qwen's model card (docs/models/qwen4.md).
# Lines are `key = value`; `#` starts a whole-line comment; string values understand \n, \t and \\.

# --- chat template. The first message starts with a system turn that is always there: the effort line, then the tools block (when tools are on).
# A system prompt of the user is a second system turn (chat.system_separate). Thinking is open after `<think>`; level off closes it at once.
chat.user_prefix = <|im_start|>user\n
chat.user_suffix = <|im_end|>\n
chat.assistant_prefix = <|im_start|>assistant\n
chat.think_on = <think>
chat.think_off = <think></think>
chat.system_prefix = <|im_start|>system\n
chat.system_suffix = <|im_end|>\n
chat.assistant_suffix = <|im_end|>\n
chat.think_close = </think>
chat.system_separate = on
chat.vision_start = <|vision_start|>
chat.vision_end = <|vision_end|>
chat.image_pad = <|image_pad|>

# --- reasoning effort: four levels. `off` is the same as think = off; the others are told to the model in the system turn. The default is high.
chat.effort_line = Reasoning effort is set to {effort}.
chat.efforts = xhigh, high, low, off
chat.effort_off = off
effort = high

# --- control tokens that Qwen4 made visible to the chat logic (Qwen3.6 had them as user-defined tokens): their text is shown and parsed
render_tokens = <think>, </think>, <tool_call>, </tool_call>, <tool_response>, </tool_response>

# --- tool calling (docs/dev/tools-calling.md): the template's own tools block; the call syntax is the one of Qwen3.6.
# Results are one `tool` turn each: tool.response_turn + response_open + result + response_close + chat.user_suffix.
tool.supported = on
tool.system_head = \n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>
tool.item_prefix = \n
tool.system_tail = \n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>
tool.system_join = \n\n
tool.call_open = <tool_call>
tool.call_close = </tool_call>
tool.function_open = <function=
tool.function_close = </function>
tool.param_open = <parameter=
tool.param_close = </parameter>
tool.name_end = >
tool.response_turn = <|im_start|>tool
tool.response_open = \n
tool.response_close = \n
tool.response_separate = on

# --- end-of-turn tokens (the GGUF's eos token <|im_end|> always ends generation too)
stop_tokens = <|im_end|>, <|endoftext|>

# --- plain defaults: the card's thinking mode. The GGUF's general.sampling.* keys (temp 1.0, top_k 20, top_p 0.95) say the same.
temp = 1.0
top_k = 20
top_p = 0.95
min_p = 0
presence_penalty = 0
draft_max = 1
think = on
cache_mib = 8192

# --- presets: the card's two sets. draft_max is 1 (Q4.9f): one draft a step gains 10 to 28% on the GPU (docs/results.md, Q4.9f) and 4 to 20% on the CPU (Q4.7); 2 and more lose or are break-even, so they stay a flag.
[preset thinking]
think = on
temp = 1.0
top_p = 0.95
top_k = 20
min_p = 0
presence_penalty = 0
draft_max = 1
cache_mib = 8192

[preset non-thinking]
think = off
temp = 0.7
top_p = 0.8
top_k = 20
min_p = 0
presence_penalty = 1.5
draft_max = 1
cache_mib = 8192
