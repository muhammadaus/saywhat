# Transcribe from your iPhone

Press the Action Button, speak, tap what you meant if a word was unclear, and paste the text anywhere. No app or
browser opens. The recording goes from your iPhone to your own server over Tailscale, and nowhere else.

## 1. On your server

```bash
hermes saywhat listen
```

It prints the address to use, such as `http://100.101.102.103:8765/voice`. It only listens on the server's
Tailscale address, so only devices your tailnet allows can reach it. There is no password; if you share your
tailnet, people whose devices can reach the server can send recordings to it. Traffic is encrypted by Tailscale,
even though the address starts with `http`.

If Hermes runs where the `tailscale` command isn't available, pass the address: `--host 100.x.y.z`. If that address
isn't there either (a container, for example), use `--host 127.0.0.1` and run `tailscale serve --bg 8765` next to it;
the address is then `https://<machine>.<tailnet>.ts.net/voice`.

To keep it running after you log out, use your usual service manager.

## 2. On your iPhone

With Tailscale connected, open **Shortcuts**, tap **+**, and add these actions in order. Words in *italics* are results
of earlier actions: tap the field, then **Select Variable**, then the action it comes from.

| # | Action | Set |
|---|---|---|
| 1 | **Record Audio** | Start Recording: Immediately |
| 2 | **Get Contents of URL** | The address from step 1. Under the arrow, Method: `POST`, Request Body: `File`, File: *Recorded Audio* |
| 3 | **Get Dictionary Value** | Value for `ask` in *Contents of URL* |
| 4 | **Repeat with Each** | Item in *Dictionary Value* (3). Put 5, 6 and 7 inside it |
| 5 | **Get Dictionary Value** | Value for `prompt` in *Repeat Item* |
| 6 | **Get Dictionary Value** | Value for `choices` in *Repeat Item* |
| 7 | **Choose from List** | Choose from *Dictionary Value* (6). Under the arrow, Prompt: *Dictionary Value* (5) |
| 8 | **Get Dictionary Value** | After End Repeat. Value for `next` in *Contents of URL* (2) |
| 9 | **Get Contents of URL** | URL: *Dictionary Value* (8). Method: `POST`, Request Body: `JSON`, one Text field named `answers` set to *Repeat Results* |
| 10 | **Get Dictionary Value** | Value for `text` in *Contents of URL* (9) |
| 11 | **Copy to Clipboard** | *Dictionary Value* (10) |
| 12 | **Show Notification** | *Dictionary Value* (10) |

Name it "saywhat", then pick it in Settings > Action Button > Shortcut. The first run asks for the microphone, for
permission to contact your server, and for notifications.

**Optional: type a word that isn't in the list.** Every list ends with "Something else". On its own it keeps the word as
heard. To type the word instead, add these after action 7, still inside the repeat:

1. **If** *Chosen Item* **is** `Something else`
2. **Ask for Input** (Text), under If
3. **Text** containing *Chosen Item*, under Otherwise

You can also spell it out, such as "k u b e c t l".

## 3. Use it

Speak and tap to stop. If every word was clear, the text is copied and a notification shows it. Otherwise a list appears
for each unclear word, at most five per recording (the least certain ones). Your picks teach
saywhat, so it asks less over time, here and in Hermes.

If most of a recording was unclear, or nothing was heard, a single list says so. Tap **Cancel**: nothing is copied.

**It asks more often here than in Hermes.** In Hermes, your agent's model reads the whole message first and settles words
whose meaning is obvious. Here only a small English model on your server checks whether each doubtful word fits its
sentence. It clears most everyday words, but it doesn't know technical terms well, so those are still asked about.

**Look back later.** Every doubtful word is kept with the words around it, including the ones it didn't ask about and
lists you cancelled. Type `/saywhat review` in Hermes to see them and to say which were wrong.

## Where your voice is kept

Every recording stays in `~/saywhat-recordings` on your server (change it with `--folder`), next to a `.json` file
with the text, what was first heard, your answers, and when each unclear word was said. Only your user account can
read them. Nothing is deleted automatically, so remove old files yourself when you want to. If you cancel, or the phone
loses its connection, the text as heard is still there.

Your iPhone may sync the copied text to your other Apple devices through Universal Clipboard. The recording isn't copied.

## If something goes wrong

- **The Shortcut can't connect:** check that Tailscale is on, then open `http://<address>:8765/` in Safari. It should
  say "saywhat is listening."
- **"That recording could not be transcribed":** the server's output has the reason. `unexpected keyword argument
  'metadata_errors'` means PyAV is too new for faster-whisper 1.2.1; run `pip install "av<17"` in the Python Hermes
  runs on.
