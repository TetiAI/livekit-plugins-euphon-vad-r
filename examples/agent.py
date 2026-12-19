"""A voice agent with Euphon VAD-R for voice activity and end of turn.

pip install livekit-plugins-euphon-vad-r
export LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
python agent.py dev
"""

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, JobProcess, cli, inference
from livekit.plugins import euphon_vad_r

server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = euphon_vad_r.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        turn_handling={
            "turn_detection": euphon_vad_r.TurnDetector(),
            "endpointing": {"min_delay": 0.3, "max_delay": 1.5},
        },
        stt=inference.STT("deepgram/nova-3", language="multi"),
        llm=inference.LLM("google/gemma-4-31b-it"),
        tts=inference.TTS("cartesia/sonic-3"),
    )
    await session.start(agent=Agent(instructions="You are a friendly voice assistant. Keep answers short."), room=ctx.room)
    await session.generate_reply(instructions="Greet the user.")


if __name__ == "__main__":
    cli.run_app(server)
