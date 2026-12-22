# Expressive speech: the LLM directs how each reply sounds.
#
# With expressive=True the LLM may mark its reply with delivery tags --
# <<sympathetic>>, [[laugh]], [[pause]] -- and the TTS performs them in its own
# markup. Captions and transcripts never show them.
#
# Works with Cartesia (Sonic 3+), Fish Audio (S2+), Inworld, Mistral (Voxtral 3),
# Camb (mars-instruct), Azure (DragonHD voices), ElevenLabs (v3/v4) and Gemini
# (3.8 TTS). Other TTS providers still get [[pause]]; any other tag is dropped,
# never spoken.
#
# Every turn prints, in order:
#   USER     what the caller said
#   LLM      the raw reply, tags and all (what goes into chat history)
#   TTS  >   each segment as sent to the TTS, tags rendered
#   CAPTION  the transcript the room sees -- flagged LEAK if a tag got through
#   metrics  LLM time-to-first-token and TTS time-to-first-byte
#
# Try "tell me a joke", "my flight got cancelled", "I got the job!".

import re
import time

import zeroruntime
from dotenv import load_dotenv
from zeroruntime import Agent, Emotion, ExpressiveInstructions, ExpressiveOptions, Pace, Pipeline, Room, Sound
from zeroruntime.inference import TurnDetector
from zeroruntime.plugins import CartesiaTTS, DeepgramSTT, ElevenLabsTTS, GeminiTTS, GoogleLLM, SileroVAD, SarvamAISTT

load_dotenv(override=True)

# expressive=True for the defaults, False to compare without, or ExpressiveOptions:
EXPRESSIVE = ExpressiveOptions(
    # Your rules after the tag guide; they win on conflict. overwrite=True replaces
    # the guide, so your text must then teach the <<emotion>> / [[sound]] tags.
    instructions=ExpressiveInstructions(text="Never laugh at a complaint or bad news.", overwrite=False),
    # Per-emotion on/off; omitted stay on. True adds a TTS's own name ("wistful" on Cartesia).
    emotions={Emotion.EXCITED: False},
    # True: every sound the TTS performs, False: none, or per-sound on/off.
    sounds={Sound.LAUGH: False, Sound.SIGH: False, Sound.BREATH: True},
    # True asks for um/uh, False forbids them, None leaves it to the LLM.
    fillers=True,
    # Pace.SLOW / Pace.FAST: clearly audible on Gemini 3.8 (about +25% / -30%); ElevenLabs v3
    # barely changes (a warning is logged). Elsewhere use the TTS's own speed setting.
    pace=Pace.FAST,
)

def build_pipeline() -> Pipeline:
    pipeline = Pipeline(
        stt=DeepgramSTT(),
        llm=GoogleLLM(),
        tts=ElevenLabsTTS(model="eleven_v3", voice="iP95p4xoKVk53GoZ742B"),
        vad=SileroVAD(),
        turn_detector=TurnDetector(),
        expressive=EXPRESSIVE,
    )
    return pipeline


class ExpressiveAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="You are Leo, a warm, upbeat travel assistant. Keep replies short.",
            pipeline=build_pipeline(),
        )

    async def on_enter(self) -> None:
        await self.session.say("Hey there! I'm Leo. What can I help you with today?")

    async def on_exit(self) -> None:
        await self.session.say("Take care, bye!")


def invoke_agent() -> None:
    zeroruntime.invoke(room=Room(name="Expressive TTS", playground=True))


if __name__ == "__main__":
    zeroruntime.serve(ExpressiveAgent, on_ready=invoke_agent)
