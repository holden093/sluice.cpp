#pragma once
#include "repl.h"

// The full-screen interface (--tui): see tui.c.
// 1 (after a message on stderr) when stdin or stdout is not a terminal or TERM is unset or dumb; main.c checks it before the model file is opened.
int tui_refuse(void);
// The conversation until the user quits; mouse: report the wheel and clicks (SGR mouse mode, switched off again on every way out). The model is loaded; the terminal goes to the alternate screen and is restored on every way out.
int tui_run(repl_cfg *c, int mouse);
