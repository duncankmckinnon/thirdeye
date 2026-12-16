# OpenTelemetry export

`thirdeye otel` sends captured sessions to any endpoint that accepts
**OTLP over HTTP with protobuf**: an OpenTelemetry Collector, or an
observability backend that takes OTLP directly. It works alongside
[Logfire](../README.md#live-observability-with-pydantic-logfire) or on its own, and is off by default.
gRPC endpoints (usually port 4317) are not supported; use the HTTP one (usually
4318).

`thirdeye setup` walks you through choosing Logfire, an OpenTelemetry endpoint,
or both. For an endpoint it asks for the URL, authentication, agents, content and
attributes, then sends a test span before saving. Without a terminal it reads
answers from standard input, but these commands suit scripts better:

```bash
thirdeye otel enable --endpoint http://localhost:4318   # turn it on
thirdeye otel test                                      # check the endpoint accepts spans
thirdeye otel status                                    # settings and last failure
thirdeye otel disable                                   # turn it off, keep the settings
thirdeye otel remove default                            # delete an endpoint
```

Only turns completed after you enable it are sent. The local store stays the
source of truth.

## Options

`thirdeye otel enable` can be run again to change one option. Anything you leave
out keeps its saved value.

| Option | Effect |
| :--- | :--- |
| `--name NAME` | Which endpoint to add or change. Default `default`. |
| `--endpoint URL` | Where to send. `/v1/traces` is added unless the URL already ends with it. |
| `--header NAME=VALUE` | Request header, usually an API key. Give only `NAME` to type the value without showing it. Repeatable; replaces the saved set. |
| `--platform NAME` | Only send this agent's sessions. Repeatable. `all` goes back to every agent. |
| `--content full\|metadata` | What to send. See below. Default `full`. |
| `--attribute NAME=VALUE` | Resource attribute on every span. Repeatable; replaces the saved set. `service.name` defaults to the agent, such as `claude`. |

These options belong to one endpoint. They don't affect Logfire or other
endpoints.

Headers are saved in `~/.thirdeye/config.yaml`, readable only by you on macOS
and Linux. Changing the endpoint drops the saved headers, so one backend's key is
never sent to another.

## Several endpoints

Give each extra endpoint a name. Each has its own headers, agents, content level
and attributes. For example, full content locally and metadata only for a team:

```bash
thirdeye otel enable --endpoint http://localhost:4318
thirdeye otel enable --name team --endpoint https://collector.example \
  --header x-api-key --content metadata --platform claude
```

`test` and `disable` cover every endpoint unless you pass `--name`. Endpoints are
sent to in parallel, and each keeps its own record of the turns it received, so
one that is slow or down does not hold up or repeat the others.

## Full content or metadata only

`full` sends prompts, replies, and tool arguments and results as captured,
without redaction.

`metadata` sends models, tool names, token counts, cost, timing, status, session
and turn ids, the repository name, other numeric values, and any variables you
chose with `thirdeye capture-env`. Prompts, replies, tool data, error text and
working directories are left out.

## Environment variables

For machines without a saved configuration. They describe the endpoint named
`default` and override its saved settings.

| Variable | Meaning |
| :--- | :--- |
| `THIRDEYE_OTEL_ENDPOINT` | Endpoint. Setting it also turns export on. |
| `THIRDEYE_OTEL_HEADERS` | `name=value,name2=value2`, with special characters percent-encoded. |
| `THIRDEYE_OTEL_CONTENT` | `full` or `metadata`. |
| `THIRDEYE_OTEL_ENABLED` | `1` or `0`. `0` turns off every OpenTelemetry endpoint. |

In a VM that is destroyed when the agent stops, also set `THIRDEYE_OTEL_SYNC=1`
so spans are sent before it goes away. `THIRDEYE_OTEL_SYNC_TIMEOUT_MS` (default
`3000`) bounds that wait, and covers every destination together.

This export ignores the standard `OTEL_*` variables, because in an agent's shell
they describe the project being worked on. The exception is `OTEL_SDK_DISABLED`,
which stops it and is reported as a failure.

## What you get

The trace is the same one Logfire receives: a `session` span, an `invoke_agent`
span per turn, a `chat` span per model call, and a `tool:` span per tool call,
using the OpenTelemetry GenAI attribute names. Cost is in `operation.cost`. How
much a backend makes of those attributes varies.

## When nothing arrives

1. `thirdeye otel test` reports the endpoint's own answer, such as `HTTP 401`.
2. `thirdeye otel status` shows the last failed export to each endpoint.
3. `thirdeye list` shows whether the session was captured at all.

Short outages are retried for a few seconds. After that the turn is dropped from
the export, never from the local store. A failure at one destination does not
affect the other.
