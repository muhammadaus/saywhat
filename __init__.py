"""saywhat: voice input for Hermes that asks instead of guessing.

A local faster-whisper STT provider measures per-word confidence. When a dictated
message has words it is unsure of, the agent offers sentence-level then word-level
choices (via ``clarify``) before acting, and every answer teaches a personal
dictionary. A practice mode scores how clearly the user is understood and, with the optional
Allosaurus phone recognizer and eSpeak NG, which sounds, stresses and intonation came out
differently. Prompt coaching
reviews how each sent prompt was phrased (word choice and the whole prompt), for feedback the user
asks for afterwards.
"""

from . import hooks, schemas, voice_inbox
from .provider import Recognizer, SaywhatTranscriptionProvider, transcribe_utterance
from .runtime import Runtime
from .shared_state import SharedCoachingStore
from .tools import Tools

TOOLSET = "saywhat"


class _LazyState:
    """Opens ``ctx.state`` on first use, so registering touches no files."""

    def __init__(self, ctx):
        self._ctx = ctx

    def get(self, key, default=None):
        return self._ctx.state.get(key, default)

    def set(self, key, value):
        self._ctx.state.set(key, value)


def register(ctx, **kwargs):
    shared = SharedCoachingStore()
    rt = Runtime(_LazyState(ctx), ctx.get_config, coaching_store=shared)
    recognizer = Recognizer()
    ctx.register_transcription_provider(SaywhatTranscriptionProvider(rt, recognizer))

    ctx.register_hook("pre_transcription", hooks.make_pre_transcription(rt))
    ctx.register_hook("pre_llm_call", hooks.make_pre_llm_call(rt))
    ctx.register_hook("post_tool_call", hooks.make_post_tool_call(rt))

    tools = Tools(rt, lambda path, target=None: transcribe_utterance(rt, recognizer, path, target=target),
                  ctx.dispatch_tool)
    ctx.register_tool(name="saywhat_practice", toolset=TOOLSET, schema=schemas.PRACTICE,
                      handler=tools.practice, emoji="🎙️")
    ctx.register_tool(name="saywhat_progress", toolset=TOOLSET, schema=schemas.PROGRESS,
                      handler=tools.progress, emoji="📈")
    ctx.register_tool(name="saywhat_prompt_coach", toolset=TOOLSET, schema=schemas.PROMPT_COACH,
                      handler=tools.prompt_coach, emoji="🧭")
    ctx.register_tool(name="saywhat_dictionary", toolset=TOOLSET, schema=schemas.DICTIONARY,
                      handler=tools.dictionary, emoji="📖")
    ctx.register_command("saywhat", tools.command, description="saywhat status, practice, prompt coaching and dictionary",
                         args_hint="[setup <terms> | practice <sentence> | practice stop | coach [summary|daily|clear] | review | recap | teach <heard> = <term> | forget <term>]")

    def make_inbox(folder):
        inbox_rt = voice_inbox.InboxRuntime(rt.store, ctx.get_config, coaching_store=shared)
        return voice_inbox.VoiceInbox(
            inbox_rt, lambda path: transcribe_utterance(inbox_rt, recognizer, path), folder)

    ctx.register_cli_command(name="saywhat", help="saywhat voice input: transcribe recordings from your phone",
                             setup_fn=voice_inbox.setup_cli, handler_fn=voice_inbox.make_cli_handler(make_inbox))
