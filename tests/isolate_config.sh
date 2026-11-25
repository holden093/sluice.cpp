# Sourced by the test scripts after they set $build: the tests never read the user's own config file (~/.config/sluice/config), an empty XDG_CONFIG_HOME stands in.
XDG_CONFIG_HOME=$(cd "$build" && pwd)/xdg-empty
mkdir -p "$XDG_CONFIG_HOME"
export XDG_CONFIG_HOME
