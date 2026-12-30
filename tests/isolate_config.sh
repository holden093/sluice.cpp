# Sourced by the test scripts after they set $build: the tests never read the user's own config.json (~/.config/sluice/config.json);
# an empty XDG_CONFIG_HOME stands in and SLUICE_CONFIG_FILE is unset.
XDG_CONFIG_HOME=$(cd "$build" && pwd)/xdg-empty
mkdir -p "$XDG_CONFIG_HOME"
export XDG_CONFIG_HOME
unset SLUICE_CONFIG_FILE
