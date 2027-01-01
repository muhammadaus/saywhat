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
verified or corrected quote.

### Pronunciation recap

`/saywhat recap` looks at your everyday dictation instead of one practice sentence. It needs Allosaurus and
eSpeak NG (above) and no answers from you: every dictation is checked in the background.

```
Your pronunciation (last 7 days)
From 212 clearly heard words in 31 recordings. American and British pronunciations both count as right.
- 'v' as in very often came out closer to 'w' as in wet, for example in every, seven, review.
    To try: touch the top teeth to the lower lip and buzz.
    Those words were still understood, so this may simply be your accent.
Misheard words you corrected:
- "read" -> "red": you said it as you meant it; the dictation got it wrong.
- "cubectal" -> "kubectl": a name or technical term, so your pronunciation is not judged.
```

- **American and British English both count as right**, word by word. `reference_accent` can add one more.
- **One word is never called a mistake.** On recordings of real non-native speakers with human ratings
  (speechocean762), Allosaurus's finding about a single word was right about one time in six. So a sound is named only
  when it fits worse than usual across at least four different words. In 63 speakers not used to set the limits, raters
  had marked the same sound in about 3 of 4 cases.
- **Misheard words** you corrected are compared with what you meant. When the recording clearly fits it, the
  recap says the dictation was wrong. Otherwise it says it can't tell, or names a sound from the list above.
- **When it has nothing to say, it says why**: a setting, a missing engine, an error from Allosaurus, or too little
  speech so far (it takes about 40 clearly heard words). English only.

`/saywhat recap clear` deletes what it collected.

### Daily report

`daily.py` prints the recap, the words misread in the last 24 hours, and one suggestion about your prompts when a recent
review supports it. It contains single words, never sentences or prompt text. Run it by hand or on a schedule:

```bash
python /absolute/path/to/saywhat/daily.py --report-dir /private/path/reports
```

With `pronunciation_analysis: all` (the default) the checking has already happened and no audio is kept. To keep that
work out of the Hermes process, set `pronunciation_analysis: daily` and `daily_queue_path` to an absolute path in a
private local directory. Recordings (up to 4 MiB each, the newest 100) then wait there until the report runs, which
checks and deletes them; any left over expire after 48 hours. Run the report with a Python that has Allosaurus,
normally the one Hermes runs on. It finds the inbox by itself. Use this only where everyone using the profile has
agreed to recordings being kept, and never share the inbox across profiles, users or machines. `--latest` shows the
recap without checking new recordings.

`/saywhat coach daily` shows setup choices without making any changes. When helping set this up, the agent should ask
whether to keep the report local or send a copy to Telegram or Discord, and confirm the profile, schedule (time and
time zone) and exact private destination. Don't infer a chat or channel from where the user happened to ask.

For Hermes cron, use a `--no-agent` script that runs the command above. After confirmation, choose `--deliver local`,
`--deliver telegram:CHAT_ID`, or `--deliver discord:CHANNEL_ID`. Telegram and Discord require an enabled adapter for
the chosen profile.

`/saywhat coach` shows the recap under the prompt review once there is enough speech. In daily mode,
`/saywhat practice` without a sentence shows it too.

Without Allosaurus or eSpeak, saywhat works as before and practice still checks intonation and pace with numpy;
`/saywhat` shows what is installed.

Practice tips about a single attempt come from the same automatic listener and are often wrong, so take them as things
to try. Normal variation is left alone (weak vowels, diphthong glides, a dropped "r" after a vowel, an American
flapped "t").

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
| `pronunciation_analysis` | `all` | `all` (practice, and everyday dictation in the background for the recap), `daily` (recordings wait for the daily report), `practice` (practice attempts only), `off` |
| `reference_accent` | `en-us` | an eSpeak voice to accept besides American and British English, which always both count; other languages use the `language` setting |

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
- **The pronunciation recap** keeps, for 30 days in the shared local file above, counts per sound with the single words
  they came from, and for doubtful words a few numbers about their sounds. No audio and no sentences.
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
