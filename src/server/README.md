# The server core

The transport of the planned `sluice-server`: one `poll()` loop, HTTP/1.1 on a TCP address and a Unix socket. It does not use the engine. The interface is in `server.h`. The HTTP contract is [docs/dev/server-api.md](../../docs/dev/server-api.md).

Build and test it alone: `cmake -S . -B build-server -DSLUICE_SERVER_CORE_ONLY=ON`, then `cmake --build build-server` and `ctest --test-dir build-server`.

## Which Host names are accepted

A web page can make its own domain name point to `127.0.0.1` (this is called DNS rebinding). Without a check, that page can then use the server from your browser. The browser still sends the page's name in the `Host` header, so the server checks it.

On TCP, the server accepts these values: `localhost`, `127.0.0.1` and `[::1]`. Each can have the listening port (for example `localhost:8080`) or no port. Upper and lower case are equal. A request with another value gets status 421 (Misdirected Request) and error type `invalid_request`. A request with no `Host` header or with two gets status 400. An HTTP/1.0 request with no `Host` header gets 421.

The setting `allowed_hosts` in `srv_config` adds names to the list. It is empty by default. Use it when you listen on another address: give the name or address that clients use, without a port. Put an IPv6 address in brackets.

On the Unix socket, the server does not check the value. File permissions control who can connect.
