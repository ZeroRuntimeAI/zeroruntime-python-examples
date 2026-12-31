# zeroruntime examples

Runnable examples for the [zeroruntime](https://zeroruntime.ai)
Python SDK.

Every file here is standalone. One file is one idea — a pipeline shape, a tool
pattern, a piece of call control — and each opens with a comment explaining
what it demonstrates and which detail is the point. Read the top of a file
before running it; that comment is the documentation.

## Layout

```
getting_started/   start here — the two pipeline modes, and tuning one
pipelines/         which slots you fill, and what that makes the agent
inference/         the same providers through the ZeroRuntime gateway
tools/             function tools, MCP servers, humans in the loop      *
context/           what the agent remembers, and handing it to another  *
speech/            what the agent says and when it stops saying it
telephony/         phone-call control
observability/     hooks, events, tracing, recording                    *
vision/            showing the model what the camera sees
avatars/           giving the agent a face                              *
duplex/            OpenAI Live duplex model gpt-live-1 support            *
distributed-agents/       one call across agents in separate processes            *
yaml_agent/        an agent defined in YAML, served with zeroruntime.load()
```

`*` — some examples in these folders need an account, an extra package or a
running service. Those folders carry their own README with the steps;
everything else runs on the setup below.

## Setup

```bash
git clone https://github.com/ZeroRuntimeAI/zeroruntime-python-examples
cd zeroruntime-python-examples
```

### With uv

```bash
uv sync
```

That creates `.venv` and installs everything. Run an example without
activating anything:

```bash
uv run getting_started/cascade_basic.py
```

### With pip

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Either way you get one environment that runs every example in this repo.

## Credentials

Every example calls `load_dotenv()`, which searches upward from the file, so
one `.env` at the repo root serves all of them:

```bash
ZERORUNTIME_AUTH_TOKEN=...
```

Then add a key per vendor the example's pipeline names. The full set across
this repo, though no single example needs all of them:

```bash
DEEPGRAM_API_KEY=...      # DeepgramSTT
CARTESIA_API_KEY=...      # CartesiaTTS
ELEVENLABS_API_KEY=...    # ElevenLabsTTS
GOOGLE_API_KEY=...        # GoogleLLM, GoogleTTS, GeminiTTS, GeminiRealtime
OPENAI_API_KEY=...        # OpenAILLM, OpenAITTS
ANTHROPIC_API_KEY=...     # AnthropicLLM
SARVAMAI_API_KEY=...      # SarvamAISTT, SarvamAITTS
SIMLI_API_KEY=...         # SimliAvatar
ANAM_API_KEY=...          # AnamAvatar
```

Providers imported from `zeroruntime.inference` reach the gateway instead of the vendor,
so they need `ZERORUNTIME_AUTH_TOKEN` and no vendor key at all — see
`inference/zeroruntime_cascade.py`. `SileroVAD` runs locally and needs nothing.

## Running

```bash
uv run getting_started/cascade_basic.py       # uv
python getting_started/cascade_basic.py       # pip, with .venv activated
```

The agent serves, joins a room, and prints a playground URL once on stdout.
Open it and talk to the agent. Ctrl-C to stop.

## The examples

### Start here

| File | What it shows |
| --- | --- |
| `getting_started/cascade_basic.py` | The smallest complete agent: STT, LLM, TTS, VAD, turn detector |
| `getting_started/realtime_basic.py` | The same call with one speech-to-speech model doing all of it |
| `getting_started/realtime_with_vad.py` | The same realtime call with VAD and denoise in front of the model |
| `getting_started/cascade_advanced.py` | Tuning end-of-utterance and barge-in on a cascade pipeline |
| `getting_started/chat_agent.py` | Typing at the agent — room chat in, chat back out |

### Pipeline shapes

| File | What it shows |
| --- | --- |
| `pipelines/composable/agent_multimodal.py` | Voice in, voice out — the map for the other three |
| `pipelines/composable/agent_llm.py` | Text in, text out |
| `pipelines/composable/agent_text_to_voice.py` | Text in, voice out |
| `pipelines/composable/agent_voice_to_text.py` | Voice in, text out |
| `pipelines/hybrid/hybrid_custom_stt_realtime.py` | Your transcriber in front of a realtime model |
| `pipelines/hybrid/hybrid_realtime_custom_tts.py` | A realtime model with your voice on the output |
| `pipelines/fallback_recovery.py` | A pipeline slot as a list — head serves, tail stands by |
| `pipelines/guardrails.py` | Input, output and regex rules on a cascade agent, checked by a judge LLM |

### ZeroRuntime inference

| File | What it shows |
| --- | --- |
| `inference/zeroruntime_cascade.py` | The same cascade through the gateway, one credential |
| `inference/zeroruntime_realtime.py` | A realtime model through the gateway, no vendor key |

### Tools

| File | What it shows |
| --- | --- |
| `tools/cascade_tool_chaining.py` | Three tools called in sequence, each fed by the last |
| `tools/mcp_example.py` | Tools from an MCP server, connected in your process |
| `tools/mcp_servers/current_time.py` | A small stdio MCP server for the above to talk to |
| `tools/n8n_workflow/appointment_telephony.py` | An n8n workflow as the toolset, over HTTP |
| `tools/human_in_the_loop/customer_agent.py` | A tool that waits on a person before answering |
| `tools/human_in_the_loop/discord_mcp_server.py` | The Discord server that blocks behind it |

### Conversation and context

| File | What it shows |
| --- | --- |
| `context/agent_context_window.py` | Bounding a long call — summarise or truncate older turns |
| `context/knowledge_base.py` | Answering from your uploaded documents, searched every turn |
| `context/agent_memory.py` | Long-term memory across calls, searched and written per turn |
| `context/handoffs/agent_sequential_handoff.py` | A tool that returns an Agent is the handoff |
| `context/handoffs/cascade_to_realtime_handoff.py` | Swapping a live call onto a realtime model |
| `context/handoffs/realtime_to_cascade_handoff.py` | And back again |
| `context/multi_agent_switch.py` | One caller, three agents, handoff in either direction |
| `context/persona_switch.py` | Five personas rebuilt live from a chat message |
| `context/translator_agent.py` | Detect the caller's language mid-call and follow it |
| `context/demo_multilang.py` | One agent in four languages, picked at startup |

### Speech control

| File | What it shows |
| --- | --- |
| `speech/utterance_handle_agent.py` | Awaiting an utterance, and tools that notice interruption |
| `speech/reply_interrupt_agent.py` | say, reply and process_text — three different things |
| `speech/enhanced_pronounciation.py` | Substitution rules applied between LLM and TTS |
| `speech/cached_tts.py` | Fixed phrases synthesised once and replayed as PCM |
| `speech/background_audio.py` | Ambience under the call, from the start or mid-call |
| `speech/wakeup_call.py` | Nudging a caller who has gone quiet |
| `speech/expressive_tts.py` | The LLM tags each reply with emotion, sounds and pace; the TTS performs them, captions stay clean |

### Telephony

| File | What it shows |
| --- | --- |
| `telephony/call_transfer.py` | Moving the caller to another number |
| `telephony/warm_transfer.py` | Briefing a supervisor on hold, then bridging them in — needs a live SIP leg |
| `telephony/dtmf_voicemail.py` | Keypad input and answering-machine detection |
| `telephony/agent_hangup.py` | The agent ending the call itself |

### Room and observability

| File | What it shows |
| --- | --- |
| `observability/pipeline_events.py` | Component errors, recording state, latency metrics |
| `observability/voice_pipeline_hooks.py` | The turn lifecycle of a cascade pipeline |
| `observability/realtime_pipeline_hooks.py` | The same lifecycle on a realtime call |
| `observability/observability_hooks.py` | OpenTelemetry, recording, and history on exit |

### Vision

| File | What it shows |
| --- | --- |
| `vision/vision_cascade.py` | Showing the model what the camera sees |
| `vision/vision_realtime.py` | The same, on a speech-to-speech pipeline |

### Avatars

| File | What it shows |
| --- | --- |
| `avatars/avatar_simli_cascade.py` | Giving a cascade agent a face, with Simli |
| `avatars/avatar_anam_cascade.py` | The same slot, with Anam and a function tool |


### Duplex

| File | What it shows |
| --- | --- |
| `duplex/openai_live_delegate_llm.py` | Sending that reasoning to an LLM you choose instead |
| `duplex/openai_live_restaurant_booking.py` | Booking a table, with a full slot that frees up mid-call |

### YAML agents

| File | What it shows |
| --- | --- |
| `yaml_agent/sunrise-clinic/spec.yaml` | The agent, its pipeline and subagents in YAML; `${NAME}` from `environment:` |
| `yaml_agent/sunrise-clinic/subagent/intake.yaml` | A subagent's steps, each completed by a result dataclass; hand-over on exit |
| `yaml_agent/sunrise-clinic/subagent/scheduling.yaml` | A subagent on its own LLM, opening with a hook and closing with a goodbye line |
| `yaml_agent/sunrise-clinic/tools/clinic.py` | Every tool, hook and result the YAML names |
| `yaml_agent/sunrise-clinic/run.py` | Loads and serves the spec; `--check` validates it without a call |
