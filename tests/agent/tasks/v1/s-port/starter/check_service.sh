#!/bin/sh
# checks the port of demo against ports.txt and the rule for ports
want=$(sed -n 's/^demo: *//p' ports.txt)
port=$(sed -n 's/^port = *//p' service.conf)
[ -n "$port" ] || { echo "no port in service.conf"; exit 1; }
[ "$port" -ge 1024 ] || { echo "port $port is below 1024"; exit 1; }
[ "$port" = "$want" ] || { echo "port $port is not the port $want of ports.txt"; exit 1; }
echo "service ok on port $port"
