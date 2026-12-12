# Regenerate with: docs/assets/demo/build.sh   (needs vhs, ttyd, glow, ffmpeg; see build.sh)
Output raw.mp4
Set Shell bash
Set FontSize 20
Set FontFamily "DejaVu Sans Mono"
Set Width 1100
Set Height 700
Set Padding 18
Set Theme "Catppuccin Mocha"
Set TypingSpeed 35ms
Set Framerate 25

Hide
Type "source $DEMO_DIR/env.sh" Enter
Sleep 600ms
Show

Sleep 300ms
Type "taccuino status" Enter
Sleep 0.9s
Type "taccuino status" Enter
Sleep 0.7s
Type "taccuino" Enter
Sleep 8.4s
Ctrl+D
Sleep 300ms
Type "clear" Enter
Type "find . -name '*.md'" Enter
Sleep 0.8s
