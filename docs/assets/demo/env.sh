# sourced (hidden) at the start of the tape: fake HOME/prompt, isolated TACCUINO_HOME, background fake daemon
: "${DEMO_DIR:?}"; : "${WORK:?}"
export TACCUINO_HOME="$WORK/data" HOME="$WORK/home" TERM=xterm-256color
export PATH="$WORK/bin:${TOOLS:-$WORK/tools}/glow/glow_3.1.0_Linux_x86_64:$PATH"
export PS1='\[\e[1;32m\]alex\[\e[0m\]:\[\e[1;34m\]~/Notes\[\e[0m\]$ '
export HISTFILE=/dev/null LANG=C.UTF-8
cd "$HOME/Notes"
python3 "$DEMO_DIR/fake_daemon.py" "$TACCUINO_HOME" "$HOME/Notes" "$WORK/note.json" >/dev/null 2>&1 &
disown
clear
