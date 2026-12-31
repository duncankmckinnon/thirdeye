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
thirdeye otel enable --endpoint https://otel.example.com   # turn it on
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
| `--endpoint URL` | Where to send. `/v1/traces` is added if missing. |
| `--header NAME=VALUE` | Request header, usually an API key. Repeatable. |
| `--platform NAME` | Only send this agent's sessions. Repeatable. `all` resets it. |
| `--content full\|metadata` | What to send. See below. Default `full`. |
| `--attribute NAME=VALUE` | Resource attribute on every span. Repeatable. |

These options belong to one endpoint. They don't affect Logfire or other
endpoints.

- Passing `--header` or `--attribute` replaces the whole saved set.
- Give `--header` only a `NAME` to type the value without showing it.
- `service.name` defaults to the agent, such as `claude`.

Headers are saved in `~/.thirdeye/config.yaml`, readable only by you on macOS
and Linux. Changing the endpoint drops the saved headers, so one backend's key is
never sent to another.

## Several endpoints

Give each extra endpoint a name. Each has its own headers, agents, content level
and attributes. For example, full content to your own backend and metadata only
for a team:

```bash
thirdeye otel enable --endpoint https://otel.example.com
thirdeye otel enable --name team --endpoint https://collector.example \
  --header x-api-key --content metadata --platform claude
```

`test` and `disable` cover every endpoint unless you pass `--name`.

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

## Receiving OpenTelemetry traces

thirdeye can also receive traces. Any agent that emits OpenTelemetry
[GenAI spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/), on any
provider or framework, becomes an ordinary session with whatever its spans
carry: prompts, model calls, tool calls, token usage and replies.

Start the receiver:

```bash
thirdeye receiver start    # run it as a background service
thirdeye receiver status   # address, spans received, and the variables below
thirdeye receiver stop     # stop and remove the service
```

`thirdeye receiver run` runs it in the foreground instead. It listens on port
4318; `--port N` on `start` or `run` picks another, which is remembered.

Set two variables where the agent runs:

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318
export OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf
```

### What thirdeye reads

Any OpenTelemetry SDK, framework or agent that exports OTLP over HTTP can send
here. thirdeye reads the GenAI attributes the spans carry and leaves out what
they do not:

| Span (`gen_ai.operation.name`) | Becomes |
| --- | --- |
| `invoke_agent` | A turn |
| `chat`, `text_completion`, `generate_content` | A model call |
| `execute_tool` | A tool call |

Prompts and replies come from `gen_ai.input.messages` and
`gen_ai.output.messages`, token usage from `gen_ai.usage.*`, and the model from
`gen_ai.response.model` or `gen_ai.request.model`. Other spans in the trace are
kept as events on the turn.

### Where sessions appear

Received sessions are in `thirdeye list`, the web UI, search, evals and
`thirdeye usage`. They are filed under a platform named after the agent's
`service.name`, which you can set with `OTEL_SERVICE_NAME`:

- The name is lower-cased, and characters other than letters, digits, `_` and
  `-` become `-`. At most 40 characters are kept.
- A name that matches a built-in agent gets an `-otlp` suffix: `claude` becomes
  `claude-otlp`.
- An empty or `unknown_service` name becomes `otlp`.

The session id is the agent's `gen_ai.conversation.id` when it sends one,
otherwise the trace id. A conversation id that cannot be used as a folder name is
replaced by a short hash.

A turn appears when it ends: when its `invoke_agent` span arrives with every
span above it. An agent that runs inside a longer span appears when that span ends, or once the trace has been quiet
for an hour. Later turns in the same trace appear the same way. A trace with no
agent span appears as one turn after a minute of quiet.

Each turn is exported once, when it is first written, to the destinations saved
in `config.yaml`. An endpoint limited to certain agents needs the platform name
in its `platforms` list in `config.yaml`.

An agent that thirdeye also captures through hooks and that sends spans here is
recorded twice, so its tokens are counted twice.

The receiver accepts traces from this machine only.

## When nothing arrives

1. `thirdeye otel test` reports the endpoint's own answer, such as `HTTP 401`.
2. `thirdeye otel status` shows the last failed export to each endpoint.
3. `thirdeye list` shows whether the session was captured at all.

Short outages are retried for a few seconds. After that the turn is dropped from
the export, never from the local store.

For traces sent to the [receiver](#receiving-opentelemetry-traces):

1. `thirdeye receiver status` shows whether it is running and how many spans it
   has received. Its service log is `~/.thirdeye/logs/receiver.log`.
2. If port 4318 is taken, often by a local OpenTelemetry collector, start it
   with `--port` and point the agent at that port.
3. A turn inside a wrapping span that has not ended appears after an hour of
   quiet. So does a turn whose agent span never arrives, marked `interrupted`.
   Spans that arrive after an `interrupted` turn are not added to the session.
4. Destinations set only in the shell environment are not used by the service.
   `start` and `status` name them; save them with `thirdeye logfire enable` or
   `thirdeye otel enable`.
