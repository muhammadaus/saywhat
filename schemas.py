"""Tool schemas the model sees."""

from .coaching import NUANCE_TAGS

PRACTICE = {
    "name": "saywhat_practice",
    "description": (
        "Pronunciation practice: the user says a sentence and saywhat compares what they meant with "
        "what speech recognition heard, word by word. action 'start' sets the sentence to practise "
        "(and plays a spoken model of it); the user then records themselves with voice mode, and each "
        "recording is a practice attempt. action 'score' scores the latest recording (or audio_path) "
        "against the sentence: per-word verdicts (clear / unclear / misheard / missed), concrete tips, "
        "a 0-100 clarity score and the change since the last attempt, and it plays a slow model of the "
        "problem words. With the optional engines installed it also reports sounds that came out "
        "differently (phone level), misplaced word stress, intonation (flat melody, rising or falling "
        "ending) and pace, with a separate pronunciation score. action 'review' gives that sound, "
        "stress and intonation feedback for the latest recording (practice, or everyday dictation "
        "when enabled), e.g. when the user asks how something sounded. action 'stop' ends practice "
        "and summarises progress. Use when the user wants to "
        "practise pronunciation or check how clearly a phrase comes across. For how a prompt was phrased "
        "(word choice, structure), use saywhat_prompt_coach instead."),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["start", "score", "review", "stop"]},
            "text": {"type": "string", "description": "The sentence the user means to say (required for start)."},
            "audio_path": {"type": "string",
                           "description": "Optional local audio file to score instead of the latest voice recording."},
        },
        "required": ["action"],
    },
}

PROGRESS = {
    "name": "saywhat_progress",
    "description": (
        "The user's speaking profile from saywhat: practised phrases with score trends, the words they "
        "most often aren't understood on, the sounds and word stress that keep coming out "
        "differently, the vocabulary saywhat has learned, and mishearings it now "
        "corrects automatically. misheard_words lists words misread in the last days with the words around them, and "
        "the ones still unconfirmed: saywhat was unsure and the user has not said whether they are right, so never "
        "present those as mistakes. The user settles them with /saywhat review. pronunciation_recap is the recap over everyday dictation: pass it on as it is, including why it is empty, and never turn an accent into a mistake. Use when the user asks how their speaking or dictation is improving, or which words were misheard. "
        "Prompt phrasing is separate: saywhat_prompt_coach action 'summary'."),
    "parameters": {"type": "object", "properties": {}},
}

DICTIONARY = {
    "name": "saywhat_dictionary",
    "description": (
        "Manage the user's personal voice dictionary, which biases speech recognition toward their "
        "vocabulary. action 'list' shows terms and learned mishearings; 'add' adds a term (e.g. a "
        "product or library name), or several with terms. When the user asks you to suggest terms (from their "
        "project, say), show the list and add only the ones they agree to; 'remove' forgets a term; 'teach' tells saywhat that what it hears "
        "as heard_as means term (offered first from then on, and automatic once the user confirms it); "
        "'reject' tells saywhat that a correction it made without asking (heard_as -> term) was wrong, so "
        "it asks next time instead."),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["list", "add", "remove", "teach", "reject"]},
            "term": {"type": "string", "description": "The word or phrase as it should be written."},
            "terms": {"type": "array", "items": {"type": "string"},
                      "description": "For add: several words or phrases the user agreed to."},
            "heard_as": {"type": "string", "description": "For teach and reject: what recognition produced."},
        },
        "required": ["action"],
    },
}

PROMPT_COACH = {
    "name": "saywhat_prompt_coach",
    "description": (
        "After-the-fact coaching on how the user PHRASED a prompt, at two levels. Word level: subtle word "
        "choice and nuance (fuzzy verbs, vague amounts and times, minimizers like 'just', absolutes, hedges, "
        "apologies, vague references, fillers, plus tone and connotation from your own read). Prompt level: "
        "the whole prompt (clear ask, ask first, one instruction per sentence, steps, constraints, restarts, "
        "stopping to think mid-sentence, plus unsaid assumptions, missing context, mixed goals and scope "
        "from your own read). Not for misheard words (saywhat asks about those itself) or pronunciation "
        "(use saywhat_practice). saywhat reviews each prompt, typed or dictated, after it is sent and never interrupts. "
        "action 'last' returns the review of the most recent prompt and how to coach it; 'record_nuance' "
        "saves the nuance tags you found for it; 'summary' shows recurring habits and the prompt-score trend; "
        "'clear' deletes the history. Use only when the user asks how they could have phrased something "
        "better or how their prompting is improving."),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["last", "record_nuance", "summary", "clear"]},
            "tags": {"type": "array", "items": {"type": "string", "enum": list(NUANCE_TAGS)},
                     "description": "For record_nuance: the nuance tags that apply to the last prompt."},
        },
        "required": ["action"],
    },
}
