# sluice architecture profile for general.architecture = nemochonk (Mistral 5 Nano Preview).
# Data, not code: docs/runbook/settings.md describes the format. The values follow the Mistral chat template.
# Lines are `key = value`; `#` starts a whole-line comment; string values understand \n, \t, \s (space) and \\.

# --- chat template. Conversations begin with <s>, then an optional system prompt turn, available tools,
# and model settings containing the reasoning effort. Assistant turns have no opening prefix and end with </s>.
chat.bos = <s>
chat.system_prefix = [SYSTEM_PROMPT]
chat.system_suffix = [/SYSTEM_PROMPT]
chat.system_first = on
chat.user_prefix = [INST]
chat.user_suffix = [/INST]
chat.assistant_suffix = </s>
chat.think_on = [THINK]
chat.think_off = [THINK][/THINK]
chat.think_close = [/THINK]

# --- reasoning effort: three levels (low, high, max). Thinking off simply closes [THINK][/THINK].
chat.effort_line = [MODEL_SETTINGS]{"reasoning_effort": "{effort}"}[/MODEL_SETTINGS]
chat.efforts = low, high, max
effort = high

# --- control tokens that must stay visible to the chat renderer and tool-call parser
render_tokens = [THINK], [/THINK], [TOOL_CALLS], [ARGS], [TOOL_RESULTS], [/TOOL_RESULTS]

# --- end-of-turn tokens (the GGUF eos token always ends generation too)
stop_tokens = </s>

# --- tool calling (docs/dev/tools-calling.md): Mistral JSON call syntax [TOOL_CALLS]name[ARGS]{...}
# Results are one [TOOL_RESULTS]...[/TOOL_RESULTS] block per call with no trailing user suffix.
tool.supported = on
tool.format = json
tool.system_head = [AVAILABLE_TOOLS][
tool.item_sep = ,\s
tool.system_tail = ][/AVAILABLE_TOOLS]
tool.call_open = [TOOL_CALLS]
tool.args_open = [ARGS]
tool.response_open = [TOOL_RESULTS]
tool.response_close = [/TOOL_RESULTS]
tool.response_separate = on
tool.response_suffix = off

# --- plain defaults
temp = 1.0
top_k = 0
top_p = 1.0
min_p = 0.005
presence_penalty = 0
draft_max = 0
think = on
cache_mib = 8192

[preset thinking]
think = on
temp = 1.0
top_p = 1.0
top_k = 0
min_p = 0.005
presence_penalty = 0
draft_max = 0
cache_mib = 8192

[preset non-thinking]
think = off
temp = 0.7
top_p = 0.95
top_k = 0
min_p = 0.005
presence_penalty = 0
draft_max = 0
cache_mib = 8192
