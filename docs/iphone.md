# Transcribe from your iPhone

Press a button, speak, tap the words saywhat wasn't sure of, and paste the text anywhere. The recording goes
from your iPhone to your own server over Tailscale, and nowhere else.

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

With Tailscale connected, open **Shortcuts**, tap **+**, and add four actions:

| Action | Set |
|---|---|
| **Record Audio** | Start Recording: Immediately |
| **Get Contents of URL** | URL: the address from step 1. Under the arrow, Method: `POST`, Request Body: `File`, File: *Recorded Audio* |
| **Get Dictionary Value** | Get *Value* for `page` in *Contents of URL* |
| **Open URLs** | *Dictionary Value* |

Name it "saywhat". Start it from the Action Button (Settings > Action Button > Shortcut), the Home Screen, or by
saying "Siri, saywhat". The first run asks for the microphone and for permission to contact your server.

## 3. Use it

Speak and tap to stop. A page from your server opens with the text. If words were unclear, tap what you meant, or
type or spell it. **Copy** puts the text on your clipboard and teaches saywhat your picks, so it asks less over time,
here and in Hermes.

## Where your voice is kept

Every recording stays in `~/saywhat-recordings` on your server (change it with `--folder`), next to a `.json` file
with the text, what was first heard, your answers, and when each unclear word was said. Only your user account can
read them. Nothing is deleted automatically, so remove old files yourself when you want to.

A page works until the server restarts or 200 newer recordings arrive. The files stay either way.

## If something goes wrong

- **The Shortcut can't connect:** check that Tailscale is on, then open `http://<address>:8765/` in Safari. It should
  say "saywhat is listening."
- **"That recording could not be transcribed":** the server's output has the reason. `unexpected keyword argument
  'metadata_errors'` means PyAV is too new for faster-whisper 1.2.1; run `pip install "av<17"` in the Python Hermes
  runs on.
