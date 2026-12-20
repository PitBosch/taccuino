"""Windows implementation of the `taccuino.platforms` interface."""
from .audio import Recorder, list_devices as list_audio_devices  # noqa: F401
from .detect import mic_users  # noqa: F401
from .service import install_service, uninstall_service, service_log, run_installer, service_installed  # noqa: F401
from .tray import tray_supported, run_tray  # noqa: F401
from .system import (IS_WIN, NO_WINDOW, claude_exe_name, harness_exe_names, command, data_dir, documents_roots,  # noqa: F401
                     ffmpeg_hint, total_ram_gb, process_memory_mb, try_lock, native_lib_name, build_hint, set_priority,
                     native_platform, cpu_simd, system_language, notify)
