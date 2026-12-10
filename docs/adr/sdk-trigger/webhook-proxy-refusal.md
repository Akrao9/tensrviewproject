# The webhook's proxy is decided at construction, as urllib decides it, and an unusable one is refused naming only its variable

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

urllib's ProxyHandler reads the proxy variables when the opener is built, and reads the proxy URL before it asks `proxy_bypass`, so a value it cannot read raises with the whole value (which can hold a password) in its text, even for a webhook `no_proxy` keeps off the proxy.

## Decision

`_proxy_of` runs when the Trigger is made, beside `build_opener`. It parses the value first, as urllib does; only a readable value is checked against `proxy_bypass`. A proxy whose host is not a plain host:port after a user part (`flight._urllib_proxy_unusable`) is refused: nothing is posted, and the line names the variable only.

## Consequences

A webhook behind a bad proxy variable is never posted, and the variable's value is never printed.

## Where

- sdk/src/tensorquill/trigger.py
