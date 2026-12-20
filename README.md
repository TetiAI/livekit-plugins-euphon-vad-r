# livekit-plugins-euphon-vad-r

[Euphon VAD-R](https://huggingface.co/tetiai/euphon-vad-r) for [LiveKit Agents](https://github.com/livekit/agents): voice activity and end-of-turn detection from audio, with one small model (6.5M parameters) that runs on your CPU. No API key, no cloud, no language setting.

- **`euphon_vad_r.VAD`**: more accurate than Silero VAD on our held-out test in 20 languages with noise, music and echo (AUC 0.983 against 0.963 for Silero VAD v6.3).
- **`euphon_vad_r.TurnDetector`**: decides from the voice whether the user has finished, without waiting for a transcript. It also tells you when the agent could say "mm-hm" while the user goes on speaking.

They work together or on their own. This is a community plugin made by [TetiAI](https://huggingface.co/tetiai), the company that develops Euphon VAD-R. It is not made or endorsed by LiveKit. Tested with livekit-agents 1.9.6.

## Install

```bash
pip install livekit-plugins-euphon-vad-r
```

## Use

```python
from livekit.plugins import euphon_vad_r

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = euphon_vad_r.VAD.load()

session = AgentSession(
    vad=ctx.proc.userdata["vad"],
    turn_handling={
        "turn_detection": euphon_vad_r.TurnDetector(),
        "endpointing": {"min_delay": 0.3, "max_delay": 1.5},
    },
    stt=..., llm=..., tts=...,
)
```

The turn detector answers when the model decides: after 0.6 s of silence, as soon as the probability reaches the calibrated threshold. If it thinks the user has not finished, LiveKit waits `max_delay`. With 1.5 s you get the settings of the [published results](https://huggingface.co/tetiai/euphon-vad-r#responsiveness). To answer faster, at the price of more cut pauses:

```python
euphon_vad_r.TurnDetector(options={"eot_min_silence_ms": 400, "eot_threshold": 0.47})
```

### The `backchannel` event

The turn detector also tells you when a short reaction from the agent fits, while the user goes on speaking:

```python
detector = euphon_vad_r.TurnDetector()

@detector.on("backchannel")
def on_backchannel(event):
    ...  # event.t, event.data["probability"]: your app decides what to do
```

To know also *which* reaction fits, add [Euphon Backchannel-R](https://huggingface.co/tetiai/euphon-backchannel-r), a small text model that follows the transcript, in 98 languages:

```bash
pip install "livekit-plugins-euphon-vad-r[reactions]"
```

```python
detector = euphon_vad_r.TurnDetector(reactions=True)   # one detector per session
session = AgentSession(turn_handling={"turn_detection": detector, ...}, ...)
detector.listen_to(session)                            # reads the transcript and the agent's words

@detector.on("backchannel")
def on_backchannel(event):
    reaction = event.data["reaction"]   # "continuer", "empathy", "positive", "ouch", ... or "none"
```

`none` means that saying nothing is better. You choose the sound or the words for each reaction.

The plugin only sends the event: it never speaks or plays anything. To play a sound, `BackgroundAudioPlayer` is better than `session.say()`, because its own track does not count as the agent's turn. The event never comes while the agent speaks, in the first 2 seconds of a turn, or within 2.5 seconds of the previous one. For fewer events use `TurnDetector(options={"reaction_rate": "low"})`.

`python agent.py download-files` downloads the model in advance, and `model_path=` loads a local file. A complete agent is in [`examples/agent.py`](examples/agent.py).

## Good to know

- **Everything stays on your machine:** the audio is never sent to a service to decide whether the user has finished.
- **Interruptions:** Euphon VAD-R can also tell a real interruption from a "mm-hm", but it must hear the agent to do it, and LiveKit does not give the agent's audio to detectors. This plugin therefore leaves interruptions to LiveKit. The [Pipecat integration](https://github.com/TetiAI/pipecat-euphon-vad-r) has them.
- **CPU:** about 3.3 ms of one core for every 20 ms of audio, for each of the two.

## Licence

Apache 2.0, for this plugin and for the model.
