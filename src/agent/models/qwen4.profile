# sluice-agent settings for Qwen4 on sluice-server. Only what the engine's own profile for Qwen4 (profiles/qwen4exp.profile, from the
# model card, docs/models/qwen4.md) says: the card's thinking mode, and the reasoning effort that is the default there. Nothing else
# is set, so the server's own values apply to the rest (min_p, presence_penalty, the length of a reply).
# What belongs to the prompt (the call syntax of tools, the effort line, the thinking tags) is made by the server's chat template
# from the request; the agent's prompt files say nothing of it. The values for the agent's own tasks come with its evaluation (A7b).
temp = 1.0
top_p = 0.95
top_k = 20
think = on
effort = high
