#!/bin/bash
# raw.mp4 (vhs) + viewer.png -> demo.gif, demo.png. Captions and the RAM badge are drawn here with ffmpeg.
set -e
: "${WORK:?}"; : "${DEMO_DIR:?}"
OUT="${OUT:-$DEMO_DIR/..}"
BADGE="${BADGE:-CPU only · ~300 MB RAM}"   # corner badge text (no colons: drawtext)
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
TV=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$WORK/raw.mp4")
FADE=0.4; VIEW=4.4
XOFF=$(python3 -c "print(round($TV-$FADE,2))")
cap() { echo "drawtext=fontfile=$FONT:text='$1':fontcolor=#cdd6f4:fontsize=24:x=20:y=14:enable='between(t,$2,$3)'"; }
badge="drawtext=fontfile=$FONT:text='$BADGE':fontcolor=#a6e3a1:fontsize=22:x=w-tw-20:y=15:enable='between(t,2.5,$XOFF)'"
ffmpeg -y -loglevel error -i "$WORK/raw.mp4" -loop 1 -t $VIEW -framerate 25 -i "$WORK/viewer.png" -filter_complex "
[0:v]fps=25,format=yuv420p[a];[1:v]fps=25,scale=1100:700,format=yuv420p[b];
[a][b]xfade=transition=fade:duration=$FADE:offset=$XOFF,pad=1100:752:0:52:color=#11111b,
$(cap '1  Taccuino listens in the background' 0 2.5),
$(cap '2  Live transcript, ask, recap, note' 2.5 $XOFF),
$(cap '3  The note is written and filed in the right project folder' $XOFF 60),
$badge[v]" -map "[v]" "$WORK/final.mp4"
ffmpeg -y -loglevel error -i "$WORK/final.mp4" -vf "fps=12,scale=900:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" "$OUT/demo.gif"
ffmpeg -y -loglevel error -sseof -0.3 -i "$WORK/final.mp4" -frames:v 1 "$OUT/demo.png"
ls -la "$OUT/demo.gif" "$OUT/demo.png"
