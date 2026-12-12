#!/bin/sh
# Taccuino installer for Linux: per-user, no sudo, no git, no compiler.
#
#   curl -LsSf https://raw.githubusercontent.com/PitBosch/taccuino/master/install.sh | sh
#   curl -LsSf .../install.sh | sh -s -- --ref v0.2.0 --no-service
#
# Options (flag or environment variable):
#   --ref REF        TACCUINO_REF=REF       branch, tag or commit to install (default: master)
#   --no-service     TACCUINO_NO_SERVICE=1  do not install the systemd user service
#   --no-download    TACCUINO_NO_DOWNLOAD=1 do not download the Parakeet library and model now
#   --whisper        TACCUINO_WHISPER=1     also install OpenVINO (Whisper on Intel GPU/NPU, several hundred MB)
#   --uninstall                             remove the service and the program (your meetings and notes are kept)
#   TACCUINO_SOURCE=URL-or-path             install from this archive/directory instead (testing)
#   TACCUINO_REPO=owner/name                install from a fork (default: PitBosch/taccuino)
# Running it again upgrades.
set -eu

REPO=${TACCUINO_REPO:-PitBosch/taccuino}
REF=${TACCUINO_REF:-master}
NO_SERVICE=${TACCUINO_NO_SERVICE:-}
NO_DOWNLOAD=${TACCUINO_NO_DOWNLOAD:-}
WHISPER=${TACCUINO_WHISPER:-}
UNINSTALL=

while [ $# -gt 0 ]; do
    case $1 in
        --ref) [ $# -ge 2 ] || { echo "--ref needs a value" >&2; exit 2; }; REF=$2; shift ;;
        --no-service) NO_SERVICE=1 ;;
        --no-download) NO_DOWNLOAD=1 ;;
        --whisper) WHISPER=1 ;;
        --uninstall) UNINSTALL=1 ;;
        -h|--help) sed -n '2,17p' "$0" 2>/dev/null | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

say() { printf '==> %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

[ "$(uname -s)" = Linux ] || die "this installer is for Linux; on Windows use install.ps1"
[ "$(id -u)" -ne 0 ] || die "run it as your normal user, not as root: Taccuino is installed per user"

BIN_DIR=${XDG_BIN_HOME:-$HOME/.local/bin}
PATH="$BIN_DIR:$HOME/.cargo/bin:$PATH"
export PATH

# --- uv (per-user, from the official installer) ---------------------------------------------------------------
if [ -n "$UNINSTALL" ]; then
    have uv || die "uv is not installed: nothing to remove"
    if uv tool list 2>/dev/null | grep -q '^taccuino '; then
        say "Stopping and removing the service"
        "$(uv tool dir --bin)/taccuino" uninstall-service || true
        uv tool uninstall taccuino
    else
        say "Taccuino is not installed as a uv tool: nothing to remove"
    fi
    say "Your data (models, meetings, config) is still in ~/.local/share/taccuino and your notes in your Documents"
    say "folder; delete them by hand if you want. uv itself was left installed."
    exit 0
fi

if ! have uv; then
    say "Installing uv (per-user, into $BIN_DIR)"
    if have curl; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    elif have wget; then
        wget -qO- https://astral.sh/uv/install.sh | sh
    else
        die "neither curl nor wget found"
    fi
    have uv || die "uv was installed but is not in PATH; open a new terminal and run this again"
fi

# --- ffmpeg: needs the system package manager, so we only say what to run ---------------------------------------
if ! have ffmpeg || ! have ffprobe; then
    ID=; ID_LIKE=
    # shellcheck disable=SC1091
    [ -r /etc/os-release ] && . /etc/os-release
    case " $ID $ID_LIKE " in
        *" debian "*|*" ubuntu "*) CMD="sudo apt install ffmpeg" ;;
        *" fedora "*|*" rhel "*) CMD="sudo dnf install ffmpeg-free   # or ffmpeg from RPM Fusion" ;;
        *" arch "*) CMD="sudo pacman -S ffmpeg" ;;
        *" suse "*|*" opensuse "*) CMD="sudo zypper install ffmpeg" ;;
        *) CMD="install ffmpeg (with ffprobe) with your package manager" ;;
    esac
    printf 'ffmpeg (and ffprobe) is required and not installed. Run this, then run the installer again:\n\n    %s\n\n' "$CMD" >&2
    exit 1
fi

# --- PipeWire / PulseAudio (needed to record; a warning only) -----------------------------------------------------
if ! have pw-dump || ! have pactl; then
    echo "warning: pw-dump and/or pactl not found. Taccuino records through PipeWire (with the PulseAudio layer):" >&2
    echo "         Ubuntu/Debian: sudo apt install pipewire pipewire-pulse pulseaudio-utils" >&2
    echo "         Fedora: sudo dnf install pipewire-utils pipewire-pulseaudio    Arch: sudo pacman -S pipewire pipewire-pulse" >&2
fi

# --- Taccuino, from a GitHub source archive (no git needed) -------------------------------------------------------
SPEC="taccuino"
[ -z "$WHISPER" ] || SPEC="taccuino[whisper]"
URL=${TACCUINO_SOURCE:-https://github.com/$REPO/archive/$REF.tar.gz}
say "Installing Taccuino ($REF) with its own Python 3.12"
uv tool install --force --refresh --python 3.12 "$SPEC @ $URL"

TACCUINO="$(uv tool dir --bin)/taccuino"
[ -x "$TACCUINO" ] || die "taccuino was not installed where expected ($TACCUINO)"

set -- setup --yes
[ -n "$NO_DOWNLOAD" ] || set -- "$@" --download
[ -n "$NO_SERVICE" ] || set -- "$@" --service
say "Running: taccuino $*"
"$TACCUINO" "$@"

cat <<EOF2

Taccuino is installed.

Next steps:
  1. Claude Code must be installed and logged in (notes are written through it): claude -p "hello"
  2. Check everything:   taccuino doctor
  3. Try it:             taccuino start "test"   (speak a minute)   taccuino stop
  4. Upgrade later:      run the same install command again
  5. Remove:             curl -LsSf https://raw.githubusercontent.com/$REPO/$REF/install.sh | sh -s -- --uninstall
If "taccuino" is not found in a new terminal, add $BIN_DIR to your PATH.
EOF2
