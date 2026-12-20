"""Everything that depends on the operating system lives here, one folder per OS (`linux/`, `windows/`).

The rest of Taccuino imports only from this module. Each folder exposes the same interface:

  IS_WIN, NO_WINDOW                    flag and subprocess arguments
  try_lock(f), command(exe, *args)     non-blocking file lock, launching .cmd/.bat
  data_dir(), documents_roots()        where data lives and where to look for "Documents"
  claude_exe_name                      name of the Claude Code executable
  harness_exe_names(name)              file names to look for on PATH for a harness CLI (.exe/.cmd on Windows)
  total_ram_gb()                       installed RAM (used by `taccuino setup` to pick the model)
  process_memory_mb(pid)               memory in MB used by `pid` (Linux PSS / Windows private bytes), or None
  set_priority(role)                   "capture" (daemon) or "background" (ASR and Haiku processes)
  Recorder                             captures microphone + system audio into a 16 kHz stereo FLAC (L=mic, R=system)
  list_audio_devices()                 text listing the audio sources (for `taccuino devices`)
  mic_users(ignore_apps, ignore_pids)  apps currently using the microphone
  install_service() / uninstall_service()  start-at-login service (systemd user unit / Task Scheduler)
  service_log(lines)                   tail of the daemon's log (journald / daemon.log), for `taccuino send-diagnostic`
  run_installer(repo, ref, env)        re-runs install.sh / install.ps1 at `ref` (`taccuino update`); True = detached
  service_installed()                  whether the start-at-login service exists (an update keeps it off if not)
  ffmpeg_hint                          how to install ffmpeg
  native_lib_name, build_hint          Parakeet library file name and how to install git/cmake/a compiler
  native_platform, cpu_simd()          name of the prebuilt library for this OS and the SIMD level the CPU runs
  tray_supported, run_tray(controller)  tray icon (`taccuino.tray.TrayController` supplies state and menu): Win32 / StatusNotifierItem on D-Bus
  system_language()                    two-letter language of the user's locale (proposed by `taccuino setup`)
  notify(title, body)                  silent desktop notification (wake words); Windows: shown by the tray, returns False

Adding an operating system only takes a new folder with this interface.
"""
import sys

if sys.platform == "win32":
    from .windows import *  # noqa: F401,F403
else:
    from .linux import *  # noqa: F401,F403
