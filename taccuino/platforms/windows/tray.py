"""Windows tray icon with plain ctypes (Shell_NotifyIcon): no pystray/Pillow, so no extra dependency and no extra RAM.

It only draws what `taccuino.tray.TrayController` says (icon colour, tooltip, menu) and forwards clicks to it.
`windll` is touched only inside `run_tray`, so the pure helpers (icon pixels, struct sizes) import and test anywhere.
"""
from __future__ import annotations

import ctypes
import os
from ctypes import wintypes as wt

tray_supported = True

WM_DESTROY, WM_TIMER, WM_NULL, WM_APP = 0x0002, 0x0113, 0x0000, 0x8000
WM_LBUTTONUP, WM_RBUTTONUP = 0x0202, 0x0205
NIM_ADD, NIM_MODIFY, NIM_DELETE = 0, 1, 2
NIF_MESSAGE, NIF_ICON, NIF_TIP, NIF_INFO = 1, 2, 4, 0x10
NIIF_WARNING, NIIF_NOSOUND = 0x2, 0x10  # balloon for wake words: warning icon, never a sound
MF_STRING, MF_GRAYED = 0, 1
TPM_RIGHTBUTTON, TPM_RETURNCMD = 2, 0x100
CALLBACK_MSG = WM_APP + 1
TIMER_ID, POLL_MS = 1, 1000
ICON_SIZE = 32

# RGB per status: listening green, recording red, paused amber, everything else grey
COLORS = {"listening": (46, 160, 67), "recording": (220, 38, 38), "paused": (234, 160, 12),
          "skipping": (234, 160, 12), "off": (140, 140, 140)}


class NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("hWnd", wt.HWND), ("uID", wt.UINT), ("uFlags", wt.UINT),
                ("uCallbackMessage", wt.UINT), ("hIcon", wt.HICON), ("szTip", wt.WCHAR * 128),
                ("dwState", wt.DWORD), ("dwStateMask", wt.DWORD), ("szInfo", wt.WCHAR * 256),
                ("uVersion", wt.UINT), ("szInfoTitle", wt.WCHAR * 64), ("dwInfoFlags", wt.DWORD),
                ("guidItem", ctypes.c_byte * 16), ("hBalloonIcon", wt.HICON)]


class ICONINFO(ctypes.Structure):
    _fields_ = [("fIcon", wt.BOOL), ("xHotspot", wt.DWORD), ("yHotspot", wt.DWORD),
                ("hbmMask", wt.HBITMAP), ("hbmColor", wt.HBITMAP)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                ("biBitCount", wt.WORD), ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
                ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                ("biClrImportant", wt.DWORD)]


class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", wt.UINT), ("lpfnWndProc", ctypes.c_void_p), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON),
                ("hCursor", wt.HANDLE), ("hbrBackground", wt.HBRUSH), ("lpszMenuName", wt.LPCWSTR),
                ("lpszClassName", wt.LPCWSTR)]


def icon_pixels(rgb: tuple[int, int, int], size: int = ICON_SIZE) -> bytes:
    """Top-down BGRA pixels (premultiplied alpha) of a filled, anti-aliased disc."""
    r, g, b = rgb
    c, rad = (size - 1) / 2, size / 2 - 1.5
    out = bytearray()
    for y in range(size):
        for x in range(size):
            d = ((x - c) ** 2 + (y - c) ** 2) ** 0.5
            a = max(0.0, min(1.0, rad + 0.5 - d))
            out += bytes((int(b * a), int(g * a), int(r * a), int(255 * a)))
    return bytes(out)


def run_tray(controller) -> None:
    u32, s32, g32, k32 = ctypes.windll.user32, ctypes.windll.shell32, ctypes.windll.gdi32, ctypes.windll.kernel32
    LRESULT = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
    u32.DefWindowProcW.argtypes, u32.DefWindowProcW.restype = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM], LRESULT
    u32.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID]
    u32.CreateWindowExW.restype = wt.HWND
    u32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
    u32.SetTimer.argtypes = [wt.HWND, ctypes.c_size_t, wt.UINT, ctypes.c_void_p]
    u32.CreatePopupMenu.restype = wt.HMENU
    u32.AppendMenuW.argtypes = [wt.HMENU, wt.UINT, ctypes.c_size_t, wt.LPCWSTR]
    u32.TrackPopupMenu.argtypes = [wt.HMENU, wt.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.HWND, ctypes.c_void_p]
    u32.DestroyMenu.argtypes = [wt.HMENU]
    u32.SetForegroundWindow.argtypes = [wt.HWND]
    u32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
    u32.DestroyWindow.argtypes = [wt.HWND]
    u32.DestroyIcon.argtypes = [wt.HICON]
    u32.CreateIconIndirect.argtypes, u32.CreateIconIndirect.restype = [ctypes.POINTER(ICONINFO)], wt.HICON
    u32.RegisterWindowMessageW.argtypes = [wt.LPCWSTR]
    u32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]
    s32.Shell_NotifyIconW.argtypes = [wt.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
    g32.CreateBitmap.argtypes, g32.CreateBitmap.restype = [ctypes.c_int, ctypes.c_int, wt.UINT, wt.UINT, ctypes.c_void_p], wt.HBITMAP
    g32.CreateDIBSection.argtypes = [wt.HDC, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD]
    g32.CreateDIBSection.restype = wt.HBITMAP
    g32.DeleteObject.argtypes = [wt.HANDLE]
    k32.GetModuleHandleW.argtypes, k32.GetModuleHandleW.restype = [wt.LPCWSTR], wt.HINSTANCE

    icons: dict[str, int] = {}

    def make_icon(status: str):
        if status in icons:
            return icons[status]
        n = ICON_SIZE
        bmi = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), n, -n, 1, 32, 0)
        bits = ctypes.c_void_p()
        color = g32.CreateDIBSection(None, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        px = icon_pixels(COLORS.get(status, COLORS["off"]), n)
        ctypes.memmove(bits, px, len(px))
        mask = g32.CreateBitmap(n, n, 1, 1, None)
        h = u32.CreateIconIndirect(ctypes.byref(ICONINFO(True, 0, 0, mask, color)))
        g32.DeleteObject(color)
        g32.DeleteObject(mask)
        icons[status] = h
        return h

    hwnd_box: list = []
    shown = {"status": None, "tip": None}

    def nid(hwnd, status, tip):
        d = NOTIFYICONDATAW()
        d.cbSize, d.hWnd, d.uID = ctypes.sizeof(NOTIFYICONDATAW), hwnd, 1
        d.uFlags, d.uCallbackMessage = NIF_MESSAGE | NIF_ICON | NIF_TIP, CALLBACK_MSG
        d.hIcon, d.szTip = make_icon(status), tip[:127]
        return d

    def refresh(hwnd, force=False):
        v = controller.poll()
        if force or (v.status, v.tooltip) != (shown["status"], shown["tip"]):
            s32.Shell_NotifyIconW(NIM_ADD if force else NIM_MODIFY, ctypes.byref(nid(hwnd, v.status, v.tooltip)))
            shown.update(status=v.status, tip=v.tooltip)
        if b := controller.take_balloon():
            d = nid(hwnd, shown["status"] or v.status, shown["tip"] or v.tooltip)
            d.uFlags |= NIF_INFO
            d.szInfoTitle, d.szInfo = b[0][:63], b[1][:255]
            d.dwInfoFlags = NIIF_WARNING | NIIF_NOSOUND
            s32.Shell_NotifyIconW(NIM_MODIFY, ctypes.byref(d))
        if controller.should_exit():
            u32.DestroyWindow(hwnd)

    def show_menu(hwnd):
        items = controller.menu()
        menu = u32.CreatePopupMenu()
        for i, it in enumerate(items, 1):
            u32.AppendMenuW(menu, MF_STRING | (0 if it.enabled else MF_GRAYED), i, it.label)
        pt = wt.POINT()
        u32.GetCursorPos(ctypes.byref(pt))
        u32.SetForegroundWindow(hwnd)  # otherwise the menu does not close when clicking elsewhere
        choice = u32.TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_RETURNCMD, pt.x, pt.y, 0, hwnd, None)
        u32.PostMessageW(hwnd, WM_NULL, 0, 0)
        u32.DestroyMenu(menu)
        if not choice:
            return
        item = items[choice - 1]
        if item.id == "open":
            os.makedirs(controller.notes_dir, exist_ok=True)
            os.startfile(controller.notes_dir)
        else:
            controller.send(item.id)
            if item.id == "quit":
                u32.DestroyWindow(hwnd)

    taskbar_created = u32.RegisterWindowMessageW("TaskbarCreated")

    def wndproc(hwnd, msg, wparam, lparam):
        try:
            if msg == WM_TIMER:
                refresh(hwnd)
            elif msg == CALLBACK_MSG and lparam in (WM_RBUTTONUP, WM_LBUTTONUP):
                show_menu(hwnd)
            elif msg == taskbar_created:  # explorer.exe restarted: the icon is gone, add it again
                refresh(hwnd, force=True)
            elif msg == WM_DESTROY:
                s32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid(hwnd, "off", "")))
                u32.PostQuitMessage(0)
                return 0
        except Exception:  # noqa: BLE001  a bug here must not kill the message loop
            import traceback
            traceback.print_exc()
        return u32.DefWindowProcW(hwnd, msg, wparam, lparam)

    proc = WNDPROC(wndproc)  # keep a reference: it is called from native code
    wc = WNDCLASSW()
    wc.lpfnWndProc, wc.lpszClassName = ctypes.cast(proc, ctypes.c_void_p), "TaccuinoTray"
    wc.hInstance = k32.GetModuleHandleW(None)
    u32.RegisterClassW(ctypes.byref(wc))
    hwnd = u32.CreateWindowExW(0, "TaccuinoTray", "Taccuino", 0, 0, 0, 0, 0, None, None, wc.hInstance, None)
    if not hwnd:
        raise OSError("could not create the tray window")
    refresh(hwnd, force=True)
    u32.SetTimer(hwnd, TIMER_ID, POLL_MS, None)
    msg = wt.MSG()
    while u32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        u32.TranslateMessage(ctypes.byref(msg))
        u32.DispatchMessageW(ctypes.byref(msg))
    for h in icons.values():
        u32.DestroyIcon(h)
