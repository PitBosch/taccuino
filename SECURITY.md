# Security

Taccuino records audio and handles meeting transcripts, so security and privacy bugs matter.

Report a vulnerability **privately** through
[GitHub security advisories](https://github.com/PitBosch/taccuino/security/advisories/new), not in a public issue.
You should get an answer within a week.

What Taccuino does by design, for reference:
- audio and transcripts stay on the machine (`<data>/meetings/`); audio is deleted after `keep_audio_days`;
- transcript text is sent to the LLM harness you configure (Claude Code, Codex, Gemini CLI, opencode or a custom
  command), which runs headless with no shell, write or web tools;
- it downloads models from Hugging Face, the prebuilt native library from this repository's releases (SHA-256
  checked) and, with the Windows installer, a portable ffmpeg (SHA-256 checked); nothing else goes online. No
  telemetry.
