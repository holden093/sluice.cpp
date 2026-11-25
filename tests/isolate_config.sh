# Sourced by the test scripts after they set $build: the tests never read the user's own config file (~/.config/sluice/config), an empty XDG_CONFIG_HOME stands in.
XDG_CONFIG_HOME=$(cd "$build" && pwd)/xdg-empty
mkdir -p "$XDG_CONFIG_HOME"
export XDG_CONFIG_HOME
# -i is retired as a user option (docs/runbook.md section 13); the multi-turn sessions of these tests run on piped input behind this test-only switch,
# to be removed with the server plan's E7.7. test_tui.sh unsets it for the refusal checks.
export SLUICE_TEST_REPL=1
