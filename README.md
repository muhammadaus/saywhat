# saywhat

**Voice input for Hermes that asks instead of guessing.**

[Watch the existing SayWhat demo on Reddit](https://www.reddit.com/r/hermesagent/comments/1ygzg7l/improving_human_speech_longterm_alongside_the/). It introduces SayWhat's goal: improving how you communicate through everyday interactions with your agent.

Dictation tools write down their best guess and move on. That works for "remind me to buy milk".
It doesn't work for "apply the kubectl manifest to the EKS cluster, then rerun the Terraform plan
with pgvector enabled", which Whisper hears as *"apply the **cubectal** manifest to the **x** cluster…
with **vector** enabled"*. An agent that acts on that guess runs the wrong command.

saywhat runs speech recognition locally and **measures how sure it is of every word**. When it isn't
sure, the agent asks you before acting. It offers whole sentences first, then individual words if
none of them is right. Your answers teach saywhat your vocabulary, so it asks less over time.

```
you (voice):  "Apply the kubectl manifest to the EKS cluster, then rerun the Terraform plan with pgvector enabled."
heard:        "Apply the cubectal manifest to the x cluster, … with vector enabled."   cubectal 54% · x 34% · vector 30%

agent ─ saywhat: Which did you say?
        ❯ Apply the kubectl manifest to the EKS cluster, … with pgvector enabled. (Recommended)
          Apply the cubectal manifest to the EKS cluster, … with pgvector enabled.
          Apply the kubectl manifest to the x cluster, … with pgvector enabled.
          None of these: let me pick word by word
          Other (type your answer)
```

Choose "word by word" and you get one question per uncertain word, shown between the words around it
(`'x' in: … manifest to the x cluster, then rerun …` → `EKS · ECS · x`). Every
pick is learned. After three confirmations a mishearing is fixed silently. In testing, the same
recording went from three uncertain words to zero questions over a few turns.

### Three outcomes for an uncertain word

| Outcome | When | What happens |
|---|---|---|
| **Correct** | The best candidate is backed by two independent signals (for example a sound-alike match *and* the biased re-listen), the recognizer itself was unsure, and saywhat's calibrated confidence reaches `auto_correct_confidence` | Fixed without asking. The agent mentions it in one line so you can object; saying it was wrong makes saywhat ask about that pair from then on. |
| **Ask** (choose) | There are candidates but the evidence is not strong enough | Sentence choices, then word choices, as above. |
| **Ask** (unfamiliar) | Nothing similar is known and the recognizer was below `ask_unfamiliar_below` | `"zorblax"` → *as heard · I'll say it again · Other*. Say it again by voice, or spell it (`z-o-r-b-l-a-x`, "zulu oscar …", or dictated letters). A word you confirm is added to your dictionary and not asked again. |

**The whole message decides whether you are asked.** Speech recognition rates each word by sound alone, so a
word can be doubtful even though the sentence makes it obvious. With `ask_back: context` (the default), a small
language model on your machine first checks each doubtful word against the words on both sides. An everyday word that
fits is not asked about, in Hermes or on your iPhone. It only ever keeps what was heard, and it leaves alone phrases
and mishearings you taught. Nothing is settled this way when much of the message is unclear. In Hermes, your
agent's model then reads the full message and the conversation for the words that are left. If only one reading makes sense, it carries on
and says in one short line how it read the word, so you can object. It asks when two readings make sense and lead
to different actions, and when the word decides what gets deleted, sent, paid for, published or deployed. Terms in
your dictionary are marked for it, so "open the full request and read the review comments" can be read as "pull
request" without a question, while "log the full request body" can stay as you said it. Nothing is added to your dictionary from a word
settled this way; only your own answers teach it. These words wait in `/saywhat review`, so you can check them later. Set `ask_back` to `always` to be asked about every doubtful word.

When most of a message is unclear, saywhat asks you to say the whole thing again instead of
asking word by word.

**Calibration.** Every answer tells saywhat whether its best guess was right. Those outcomes are
kept per confidence level and blended with the heuristic estimate, so corrections without asking
only happen at confidence levels where saywhat has actually been right for *you*, and become rarer
after it is wrong. One- and two-letter words, function words and confidently heard words are never
rewritten without asking. `/saywhat` shows how often the best guess was right and how many
automatic corrections were undone.

## How it works

| Piece | What it does |
|---|---|
| **STT provider `saywhat`** | Local [faster-whisper](https://github.com/SYSTRAN/faster-whisper) with per-word probabilities. Words below the confidence threshold become *uncertain spans*. Each span gets ranked candidates from four sources: your learned mishearings; sound-alike matches against your dictionary and a seed lexicon of ~165 technical terms (letter-name aware, so "x" → EKS); a second **re-listen** pass biased toward those candidates; and the words exactly as heard. |
| **`pre_transcription` hook** | Puts your personal vocabulary into the recognizer prompt, for any STT provider. |
| **`pre_llm_call` hook** | When your message is a fresh dictation with uncertain words, asks the agent to settle them from the whole message, and to confirm via `clarify` when the meaning is still unclear: sentence choices, then word choices. Typed messages and confident dictation pass through untouched. |
| **`post_tool_call` hook** | Reads your `clarify` answers and learns *heard → meant* pairs. It only learns about words saywhat itself flagged, so a confused or prompt-injected model can't rewrite your dictionary. |
| **Practice mode** | Say a sentence you want to get across. saywhat compares what you meant with what a *neutral* listener (no personal vocabulary) heard, gives word-by-word verdicts and concrete tips ("spell it out: E. K. S."; "the 'pg' sound didn't come through"), plays a slow model pronunciation, and tracks your score across attempts. |
| **Pronunciation analysis** (optional) | Below the word level. [Allosaurus](https://github.com/xinjli/allosaurus) recognizes the *phones* you actually produced, [eSpeak NG](https://github.com/espeak-ng/espeak-ng) gives the phones the sentence calls for, and a feature-weighted alignment points at the sounds that came out differently ("'th' as in think came out closer to 's' as in sip: let the tongue rest lightly between the teeth"). Pitch, loudness and timing (Praat via `praat-parselmouth`, or a built-in numpy tracker) check **word stress** (which syllable stood out), **intonation** (a flat melody, a question that should rise, a statement that should fall) and **pace**. All on CPU, all local. |
| **Prompt coaching** | After a prompt is sent (typed or dictated), saywhat reviews how it was *phrased*, at two levels. **Word level**: fuzzy verbs ("handle", "look into"), vague amounts and times ("a bit faster", "soon"), minimizers ("just", "quick"), absolutes, hedges, apologies, vague references, fillers. **Whole prompt**: is there a clear ask and does it come first, one instruction per sentence, steps and constraints stated, restarts, stopping to think mid-sentence. This local review is plain heuristics and **never interrupts the turn**. When you ask for coaching, your agent's model adds the nuance a rule can't catch (tone, connotation, unsaid assumptions, mixed goals) and shows a rewrite. |
| **Personal dictionary** | Terms you use, mishearings you taught, words you confirmed, and pairs you said were wrong. Terms are ranked by use and recency (a 90-day half-life), and are reinforced each time they are heard in your dictation, so the recognizer hints follow what you say now; terms you stopped using fade from the hints but are never deleted. |
| **Speaking profile** | Practice history and your hardest words. Those words feed back into everyday dictation, so recognition adapts to *your* accent instead of asking you to lose it. |

## Install

```bash
hermes plugins install muhammadaus/saywhat --enable
hermes config set stt.provider saywhat
```

Then use Hermes voice mode as usual (default <kbd>Ctrl</kbd>+<kbd>B</kbd> to record). Voice messages on
Telegram, Discord, Slack and the other gateways go through the same provider.

The first transcription downloads the Whisper model you choose (`base` by default, ~150 MB).

## Use

**Talking to the agent:** nothing to learn. Speak, and when saywhat is unsure you get a choice.

**Practice:**

```
/saywhat practice Apply the kubectl manifest to the EKS cluster
   … record yourself (voice mode); each recording is scored and coached …
/saywhat practice stop
```

You can also just ask: *"I want to practise saying 'PostgreSQL replication slot'"* (the
`saywhat_practice` tool).

**Sounds, stress and intonation.** Install the optional pieces and practice feedback goes below the
word level:

```bash
pip install allosaurus praat-parselmouth     # into the Python Hermes runs on (praat-parselmouth is optional)
brew install espeak-ng                        # or: apt install espeak-ng / winget install espeak-ng
```

Each practice attempt then also reports a *pronunciation score* (the share of expected sounds that
came out right, separate from the clarity score), the one or two sounds per word that came out
differently with a mouth-position tip, a syllable stressed in the wrong place ("TO-day" for
"to-DAY"), and whether the melody was flat, the ending rose or fell as the sentence calls for, and
the pace. Ask *"how did that sound?"* after a recording for the same review
(`saywhat_practice` action `review`). Practice and review replies show the full recognized transcript
first, separately from any practice sentence and tips. This is what speech recognition heard, not a
verified or corrected quote. Set `pronunciation_analysis` to `all` to analyze everyday
dictation too, in the background against what was transcribed, so recurring sound habits build up
in your speaking profile without slowing the conversation.

### Daily feedback, then optional practice

Daily reporting is optional and summarizes prompt reviews recorded in the last 24 hours (up to
the retained history limit). The coaching history is shared by default across the user's profiles;
the daily summary gives one suggestion about intent, scope, or other context that affects the
result when supported by a recent review. It does not show prompt text. A prompt-quality-only
report does not require saving or scoring audio. To also include pronunciation on a **single-user
profile**, opt in to `pronunciation_analysis: daily` and set
`daily_queue_path` to an absolute path in a private local directory. SayWhat's transcription
provider saves successfully transcribed, non-practice clips (up to 4 MiB each, 30 pending) to
that inbox. The daily worker compares audio for individually confirmed words against the reference
pronunciation, never the unconfirmed transcript. It reports only actionable sound differences;
unconfirmed clips are not scored, and pending clips expire after 24 hours. It gives no live
pronunciation feedback in this mode. This doesn't change how Hermes
responds to normal dictated requests or enable a Telegram gateway on its own. Use short voice
notes (up to 60 seconds for phone analysis). Enable only on a profile where everyone using it
has agreed to recording retention; never share a queue across profiles or users.

Run the prompt-quality report and keep dated text files for later reading:

```bash
python /absolute/path/to/saywhat/daily.py --report-dir /private/path/reports
```

On a worker that can read the inbox and run Allosaurus and eSpeak, pass the queue path to add
pronunciation to the same report:

```bash
python /absolute/path/to/saywhat/daily.py /private/path/queue.sqlite3 --report-dir /private/path/reports
```

Run the command by hand or on a daily schedule. Batching and scheduled delivery are both opt-in.
`/saywhat coach daily` shows setup choices without making any changes. When helping set this up,
the agent should ask whether to leave batching off, keep the report local, or send a copy to
Telegram or Discord, and whether to include pronunciation. Before enabling recording retention or registering a job, confirm the profile,
schedule (time and time zone), and exact private destination, if any. Don't infer a chat or channel
from where the user happened to ask: the report may contain confirmed individual words.

For Hermes cron, use a `--no-agent` script that runs the command above. After confirmation,
choose `--deliver local`, `--deliver telegram:CHAT_ID`, or `--deliver discord:CHANNEL_ID`.
Telegram and Discord require an enabled adapter for the chosen profile. They send the same report
that the worker prints and optionally saves. Tell the user the prompt-quality summary is from the
shared coaching history. The daily report does not include full voice transcripts.

`/saywhat coach` and
`/saywhat coach summary` show prompt quality and saved pronunciation feedback together, with
separate labels and scores. With daily mode they read the latest local batch; otherwise they use
the latest available voice analysis. Reading feedback never starts scoring or recording.

If enabled, pronunciation adds each full “I heard” transcript, sound-match estimate, and tips. No
report is emitted when neither section has data. Successful clips are removed from the inbox; clips that fail to score
are retained for retry. The inbox isn't an audio archive. Use `--latest` to reprint the last report
without processing. Do not copy the inbox to a shared machine.

When you want to practice, type `/saywhat practice` without a sentence. It shows flagged words
and excerpts from the latest completed daily report without starting recording, scoring anything,
or asking for a new attempt. The daily batch is optional and does not change legacy practice mode
for users who don't enable it.

Without Allosaurus or eSpeak, saywhat works as before and still checks intonation and pace with
numpy; `/saywhat` shows what is installed.

The phone recognizer is an automatic listener and can be wrong, so saywhat stays conservative: a
sound is only called out when the recognizer was confident it heard a *different* sound (a near-tie
with the right sound counts as right), dropped sounds only count where recognition also struggled
with that word, and normal accent variation is left alone (weak vowels, diphthong glides, a dropped
"r" after a vowel, an American flapped "t"). The reference accent is `en-us` by default; set
`reference_accent` to `en-gb` (or any eSpeak voice) to compare against another. The thresholds have
not yet been benchmarked on a corpus of real learner speech.

**Look back on misheard words.** Every word saywhat was unsure of is kept with the words around it, from Hermes and
from your iPhone, whether it asked, settled the word from the sentence, or fixed it:

```
/saywhat review              what was misread and what you meant, a tip for each, and the words still unconfirmed
/saywhat review 1 = drive    number 1 was wrong: you said "drive"
/saywhat review 1 ok         number 1 was right as heard
/saywhat review clear        delete these words (your dictionary stays)
```

A word you weren't asked about, or didn't answer, stays *unconfirmed*: it isn't counted as a mistake and never
teaches your dictionary until you say which it was. You can also ask the agent *"which words did it mishear this
week?"*; it can discuss them but not confirm them. A word saywhat heard wrongly while sounding sure can't be listed,
because nothing marked it as doubtful.

**Prompt coaching** (after the fact, never mid-conversation):

```
/saywhat coach            your last prompt: prompt score, word-level and whole-prompt habits, a tip each
/saywhat coach summary    habits that keep coming up across recent prompts, and the score trend
/saywhat coach clear      delete the prompt history
```

Or ask: *"How could I have phrased that better?"* The agent calls `saywhat_prompt_coach`, adds its own
read of tone and nuance, and shows you a rewrite that keeps your intent. The nuance it finds is saved
as fixed tags (e.g. `tone_too_soft`, `implied_assumption`), so habits that keep coming up show in the
summary. Typed and dictated prompts are both reviewed by default, so coaching works even if you never
use voice; set `coach_prompts` to `voice` for dictated prompts only, or `off` to stop. Recognition
checks still apply only to dictation: typed messages are never questioned or corrected.

**Which feature is which** (they don't overlap):

| You want to know… | Feature | Ask with |
|---|---|---|
| Did it hear the right words? | Recognition + dictionary | automatic `clarify` questions, `/saywhat teach` |
| Do I pronounce this clearly? Which sounds, stress or intonation are off? | Practice | `/saywhat practice <sentence>`, "how did that sound?" |
| Did I phrase my request well? | Prompt coaching | `/saywhat coach`, "how could I have phrased that better?" |

Coaching reviews the text you finally meant (after any `clarify` answer), never comments on
pronunciation or pace, never changes your dictionary, and reports a *prompt score* that is separate
from practice's clarity score.

**Your dictionary.** Make your own when you start: speech recognition gets much better at words it has been
told to expect. saywhat comes with no preset list for this; it suggests setup once, on your first dictated message.

```
/saywhat setup pull request, unit tests, staging, pgvector
/saywhat                          status: terms, automatic fixes, hardest words
/saywhat teach engine x = nginx   always turn "engine x" into nginx
/saywhat forget nginx
```

If saywhat corrected something without asking and got it wrong, just say so; the agent calls
`saywhat_dictionary` with `reject`, and that pair is asked about from then on.

List about 10 to 40 words and phrases you say often, especially ones it gets wrong. Recognition uses the 40
you use most; much longer lists made it drop words in our tests. Not sure what to list? Ask the agent to *"suggest terms from this
project for my voice dictionary"* and choose from what it shows you. Phrases help too: with "pull request" in
your dictionary, hearing "full request" makes saywhat check which you meant, even when the recognizer sounded sure.

If you only dictate in English, set `language` to `en`: auto-detection sometimes took accented English for another
language in our tests. If words are still missed, `whisper_model: small` was noticeably more accurate than `base`
and took up to twice as long on a 4-core CPU.

Or ask the agent ("add Supabase to my voice dictionary"). It uses the `saywhat_dictionary` tool.
A fix the *model* teaches is offered first but only becomes automatic once you confirm it.

**Progress:** ask "how is my pronunciation improving?" (the `saywhat_progress` tool).

## Transcribe from your iPhone

`hermes saywhat listen` turns your server into a private transcriber: an iPhone Shortcut records you and sends the
audio over Tailscale, asks about unclear words in a small list, and copies the text. No app or browser opens. See
[docs/iphone.md](docs/iphone.md).

## Settings

`plugins.entries.saywhat.settings` in `config.yaml`, or the plugin settings form in Hermes Desktop:

| key | default | meaning |
|---|---|---|
| `whisper_model` | `base` | `tiny` … `large-v3`, `distil-large-v3`, `turbo` |
| `language` | auto | BCP-47 hint, e.g. `en`, `ja` |
| `device` | `auto` | `auto`, `cpu`, `cuda` |
| `threshold` | `0.6` | ask about words the recognizer is less sure of than this |
| `auto_correct_after` | `3` | confirmations before a mishearing is fixed silently |
| `auto_correct_confidence` | `0.9` | calibrated confidence needed to fix a strongly supported mishearing without asking; `1` turns it off |
| `ask_unfamiliar_below` | `0.45` | ask you to repeat or spell a word nothing similar is known for, below this confidence; `0` turns it off |
| `ask_back` | `context` | `context`: ask only when the sentence and the whole message leave the meaning unclear; `always`: ask about every uncertain word |
| `max_candidates` | `4` | choices per uncertain word |
| `match_window_seconds` | `300` | how long a recording stays matched to your next message |
| `coach_prompts` | `all` | review sent prompts for later coaching: `all` (typed and dictated), `voice` (dictated only), `off` |
| `pronunciation_analysis` | `practice` | sound, stress and intonation analysis: `practice` (practice attempts), `all` (also everyday dictation, in the background), `off` |
| `reference_accent` | `en-us` | eSpeak voice for the reference pronunciation of English, e.g. `en-gb`; other languages use the `language` setting |

## Privacy and what it touches

- **Audio stays local.** Transcription runs on your machine with faster-whisper. saywhat makes no
  network calls of its own. On first use, faster-whisper downloads the model you picked from
  Hugging Face (`huggingface.co`) into the Hugging Face cache. If you install Allosaurus, its first
  use downloads its phone model (a few hundred MB with PyTorch already installed by pip) from the
  Allosaurus GitHub releases into its package folder. Pronunciation analysis itself runs offline.
- **`hermes saywhat listen` keeps recordings.** It is off unless you run it. It listens only on the machine's
  Tailscale address or localhost, and saves each recording and its text in `~/saywhat-recordings` until you
  delete them.
- **The sentence check is local too.** It reads the transcript, never the audio, with
  [DistilBERT](https://huggingface.co/Xenova/distilbert-base-uncased) (English, 68 MB), downloaded from Hugging Face in
  the background the first time a word is doubtful. Until it is there, saywhat asks more often. It is skipped when
  `language` is set to something other than English, and with `ask_back: always`.
- **Prompt coaching asks your LLM only when you ask for coaching.** The nuance read sends your last
  prompt and its local review to the model Hermes already uses; nothing is sent after ordinary prompts.
- **Dictated turns carry extra context to your LLM.** For an uncertain dictation, the confidence
  report and candidate sentences are added to your message, so they reach whichever model provider
  Hermes uses.
- **Model pronunciations use your configured Hermes TTS** (`text_to_speech`), which may be a cloud
  service; the practice sentence is sent to it. In an interactive terminal the audio is played with
  the system player (`afplay`, `ffplay`, `paplay` or `aplay`) as a short detached process. On
  gateway hosts (Telegram, Discord, …) nothing is played on the server; the agent attaches the audio
  to its reply instead.
- **Profile-specific voice learning** (in that profile's Hermes `plugin-data`): your dictionary and
  learned mishearings, counts of how often its best guess was right, the most recent transcript with
  word timings (never audio), practice scores,
  and hardest words. This lets each agent adapt to the vocabulary and accent habits relevant to its
  own work without leaking them into other profiles.
- **Shared prompt reflection** (one local user-level file at
  `~/.hermes/plugin-data/saywhat/shared-coaching.json`): prompt-coaching scores and habit names for
  your last 50 prompts across all profiles. Voice/dictated and typed prompts are kept as separate
  sources in that reflection, so the summary can distinguish general prompting habits from voice
  activity. Only the text of the most recent prompt is kept in full. `/saywhat coach clear` clears this
  shared coaching history for every profile. Set `HERMES_SAYWHAT_SHARED_COACHING_PATH` to relocate
  the shared local file.
- **Words kept for review** (same shared file): the doubtful words of the last 30 days, at most 300, each with up to
  five words on either side. All your profiles can show them. `/saywhat review clear` deletes them. If you schedule the
  daily report, it lists the misread words you confirmed and how many are waiting, without their sentences, and goes
  wherever you send that report.
- **Files read:** only an `audio_path` you or the agent pass to `saywhat_practice`, and only if it
  is an existing local audio file. URLs and other FFmpeg inputs are refused.
- **Pronunciation analysis** keeps only findings (which sounds, stress and melody, and counts of the
  sounds that keep coming out differently), never audio. A temporary 16 kHz WAV is written for the
  phone recognizer and deleted right after.
- No credentials, no telemetry, no shell commands besides the audio player above and, when it is
  installed, `espeak-ng` (run with the practice sentence's words to look up their pronunciation).

## Development

```bash
# tests import Hermes's transcription provider ABC, so run them from a Hermes checkout's venv
<hermes-agent>/venv/bin/python -m pip install pytest "faster-whisper>=1.1.0,<2"
<hermes-agent>/venv/bin/python -m pytest -q tests
hermes plugins validate . --install-deps
```

`tests/test_provider_audio.py` synthesizes real speech with macOS `say` and runs it through
faster-whisper. It skips elsewhere. `tests/test_pronunciation.py` runs without the optional engines;
its end-to-end test runs when `allosaurus` and `espeak-ng` are installed
(`pip install -e '.[pronunciation]'`).

## License

MIT
