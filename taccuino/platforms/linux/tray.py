"""Linux tray icon: a StatusNotifierItem with a dbusmenu menu, spoken over the session D-Bus with jeepney (pure Python,
no GTK). Shown by KDE, XFCE, LXQt, Cinnamon and GNOME with the AppIndicator extension (on by default on Ubuntu).

It only draws what `taccuino.tray.TrayController` says (icon colour, tooltip, menu) and forwards clicks to it, like the
Windows tray. `TrayItem` turns D-Bus method calls into replies and has no connection, so it is tested without a bus;
`run_tray` owns the connection and the loop.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import time

# Needs a session bus (a desktop login; the systemd user service inherits it) and jeepney.
tray_supported = bool(os.environ.get("DBUS_SESSION_BUS_ADDRESS")) and importlib.util.find_spec("jeepney") is not None

SNI_PATH, MENU_PATH = "/StatusNotifierItem", "/MenuBar"
SNI_IFACE, MENU_IFACE = "org.kde.StatusNotifierItem", "com.canonical.dbusmenu"
WATCHER = "org.kde.StatusNotifierWatcher"
PROPS_IFACE, INTRO_IFACE = "org.freedesktop.DBus.Properties", "org.freedesktop.DBus.Introspectable"
POLL_S = 1.0
ICON_SIZE = 32

# same colours as the Windows tray: listening green, recording red, paused amber, everything else grey
COLORS = {"listening": (46, 160, 67), "recording": (220, 38, 38), "paused": (234, 160, 12),
          "skipping": (234, 160, 12), "off": (140, 140, 140)}

INTROSPECT = f"""<node>
 <interface name="{SNI_IFACE}">
  <property name="Category" type="s" access="read"/><property name="Id" type="s" access="read"/>
  <property name="Title" type="s" access="read"/><property name="Status" type="s" access="read"/>
  <property name="WindowId" type="i" access="read"/><property name="IconName" type="s" access="read"/>
  <property name="IconPixmap" type="a(iiay)" access="read"/><property name="OverlayIconName" type="s" access="read"/>
  <property name="OverlayIconPixmap" type="a(iiay)" access="read"/>
  <property name="AttentionIconName" type="s" access="read"/>
  <property name="AttentionIconPixmap" type="a(iiay)" access="read"/>
  <property name="AttentionMovieName" type="s" access="read"/>
  <property name="ToolTip" type="(sa(iiay)ss)" access="read"/><property name="ItemIsMenu" type="b" access="read"/>
  <property name="Menu" type="o" access="read"/>
  <method name="ContextMenu"><arg type="i" direction="in"/><arg type="i" direction="in"/></method>
  <method name="Activate"><arg type="i" direction="in"/><arg type="i" direction="in"/></method>
  <method name="SecondaryActivate"><arg type="i" direction="in"/><arg type="i" direction="in"/></method>
  <method name="Scroll"><arg type="i" direction="in"/><arg type="s" direction="in"/></method>
  <signal name="NewIcon"/><signal name="NewToolTip"/><signal name="NewStatus"><arg type="s"/></signal>
 </interface>
 <interface name="{MENU_IFACE}">
  <property name="Version" type="u" access="read"/><property name="TextDirection" type="s" access="read"/>
  <property name="Status" type="s" access="read"/><property name="IconThemePath" type="as" access="read"/>
  <method name="GetLayout"><arg type="i" direction="in"/><arg type="i" direction="in"/><arg type="as" direction="in"/>
   <arg type="u" direction="out"/><arg type="(ia{{sv}}av)" direction="out"/></method>
  <method name="GetGroupProperties"><arg type="ai" direction="in"/><arg type="as" direction="in"/>
   <arg type="a(ia{{sv}})" direction="out"/></method>
  <method name="GetProperty"><arg type="i" direction="in"/><arg type="s" direction="in"/>
   <arg type="v" direction="out"/></method>
  <method name="Event"><arg type="i" direction="in"/><arg type="s" direction="in"/><arg type="v" direction="in"/>
   <arg type="u" direction="in"/></method>
  <method name="EventGroup"><arg type="a(isvu)" direction="in"/><arg type="ai" direction="out"/></method>
  <method name="AboutToShow"><arg type="i" direction="in"/><arg type="b" direction="out"/></method>
  <method name="AboutToShowGroup"><arg type="ai" direction="in"/><arg type="ai" direction="out"/>
   <arg type="ai" direction="out"/></method>
  <signal name="LayoutUpdated"><arg type="u"/><arg type="i"/></signal>
 </interface>
</node>"""


def icon_pixels(rgb: tuple[int, int, int], size: int = ICON_SIZE) -> bytes:
    """ARGB32 pixels in network byte order (what StatusNotifierItem wants) of a filled, anti-aliased disc."""
    r, g, b = rgb
    c, rad = (size - 1) / 2, size / 2 - 1.5
    out = bytearray()
    for y in range(size):
        for x in range(size):
            d = ((x - c) ** 2 + (y - c) ** 2) ** 0.5
            a = max(0.0, min(1.0, rad + 0.5 - d))
            out += bytes((int(255 * a), r, g, b)) if a else bytes(4)
    return bytes(out)


class TrayItem:
    """The StatusNotifierItem and its menu as data: `handle` answers a method call, `refresh` says which signals to
    send after polling the controller. Menu item ids are 1..n in the order of `controller.menu()` (0 is the root)."""

    def __init__(self, controller, open_folder=None):
        self.controller = controller
        self.open_folder = open_folder or _open_folder
        self.view = controller.poll()
        self.items = controller.menu()
        self.revision = 1
        self._pixmaps: dict[str, list] = {}

    # --- state ---
    def refresh(self) -> list[tuple[str, str, str, tuple]]:
        """Polls the controller; returns the signals to emit as (path, interface, member, (signature, body))."""
        view, items = self.controller.poll(), self.controller.menu()
        out = []
        if view.status != self.view.status:
            out.append((SNI_PATH, SNI_IFACE, "NewIcon", ("", ())))
        if view.tooltip != self.view.tooltip:
            out.append((SNI_PATH, SNI_IFACE, "NewToolTip", ("", ())))
        self.view = view
        if items != self.items:
            self.items, self.revision = items, self.revision + 1
            out.append((MENU_PATH, MENU_IFACE, "LayoutUpdated", ("ui", (self.revision, 0))))
        return out

    def pixmap(self) -> list:
        status = self.view.status if self.view.status in COLORS else "off"
        if status not in self._pixmaps:
            self._pixmaps[status] = [(ICON_SIZE, ICON_SIZE, icon_pixels(COLORS[status]))]
        return self._pixmaps[status]

    def sni_props(self) -> dict:
        tip = ("", [], "Taccuino", self.view.tooltip.removeprefix("Taccuino: "))
        return {"Category": ("s", "ApplicationStatus"), "Id": ("s", "taccuino"), "Title": ("s", "Taccuino"),
                "Status": ("s", "Active"), "WindowId": ("i", 0), "IconName": ("s", ""),
                "IconPixmap": ("a(iiay)", self.pixmap()), "OverlayIconName": ("s", ""),
                "OverlayIconPixmap": ("a(iiay)", []), "AttentionIconName": ("s", ""),
                "AttentionIconPixmap": ("a(iiay)", []), "AttentionMovieName": ("s", ""),
                "ToolTip": ("(sa(iiay)ss)", tip), "ItemIsMenu": ("b", True), "Menu": ("o", MENU_PATH)}

    @staticmethod
    def menu_props() -> dict:
        return {"Version": ("u", 3), "TextDirection": ("s", "ltr"), "Status": ("s", "normal"),
                "IconThemePath": ("as", [])}

    def item_props(self, i: int) -> dict:
        if i == 0:
            return {"children-display": ("s", "submenu")}
        it = self.items[i - 1]
        return {"label": ("s", it.label.replace("_", "__")), "enabled": ("b", bool(it.enabled)), "visible": ("b", True)}

    def layout(self, parent: int = 0) -> tuple:
        if parent == 0:
            kids = [("(ia{sv}av)", (i, self.item_props(i), [])) for i in range(1, len(self.items) + 1)]
            return 0, self.item_props(0), kids
        return parent, self.item_props(parent), []

    def click(self, i: int) -> None:
        if not 1 <= i <= len(self.items):
            return
        it = self.items[i - 1]
        if it.id == "open":
            self.open_folder(self.controller.notes_dir)
        elif self.items[i - 1].enabled:
            self.controller.send(it.id)

    # --- method calls ---
    def handle(self, path: str, iface: str, member: str, body: tuple) -> tuple[str, tuple]:
        """Returns (signature, body) of the reply; raises KeyError for an unknown method or property."""
        if iface == INTRO_IFACE and member == "Introspect":
            return "s", (INTROSPECT,)
        if iface == PROPS_IFACE:
            props = self.sni_props() if path == SNI_PATH else self.menu_props() if path == MENU_PATH else {}
            if member == "GetAll":
                return "a{sv}", (props,)
            if member == "Get":
                return "v", (props[body[1]],)
            raise KeyError(member)
        if path == SNI_PATH and iface in (SNI_IFACE, ""):
            if member in ("Activate", "SecondaryActivate", "ContextMenu", "Scroll"):
                return "", ()  # ItemIsMenu: the host opens the menu itself
        if path == MENU_PATH and iface in (MENU_IFACE, ""):
            if member == "GetLayout":
                return "u(ia{sv}av)", (self.revision, self.layout(body[0]))
            if member == "GetGroupProperties":
                ids = body[0] or list(range(len(self.items) + 1))
                return "a(ia{sv})", ([(i, self.item_props(i)) for i in ids if 0 <= i <= len(self.items)],)
            if member == "GetProperty":
                return "v", (self.item_props(body[0])[body[1]],)
            if member == "Event":
                if body[1] == "clicked":
                    self.click(body[0])
                return "", ()
            if member == "EventGroup":
                for i, event, _data, _ts in body[0]:
                    if event == "clicked":
                        self.click(i)
                return "ai", ([],)
            if member == "AboutToShow":
                return "b", (False,)
            if member == "AboutToShowGroup":
                return "aiai", ([], [])
        raise KeyError(member)


def _open_folder(path) -> None:
    os.makedirs(path, exist_ok=True)
    subprocess.Popen(["xdg-open", str(path)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)


def run_tray(controller) -> None:
    if not tray_supported:
        raise SystemExit("The tray icon needs a desktop session bus and jeepney (pip install jeepney).")
    from jeepney import DBusAddress, HeaderFields, MatchRule, MessageFlag, MessageType, message_bus
    from jeepney import new_error, new_method_call, new_method_return, new_signal
    from jeepney.io.blocking import open_dbus_connection

    conn = open_dbus_connection(bus="SESSION")
    item = TrayItem(controller)
    name = f"org.kde.StatusNotifierItem-{os.getpid()}-1"
    conn.send(message_bus.RequestName(name))
    # a restarted shell / panel brings a new watcher: register again when it appears
    rule = MatchRule(type="signal", sender="org.freedesktop.DBus", interface="org.freedesktop.DBus",
                     member="NameOwnerChanged", path="/org/freedesktop/DBus")
    rule.add_arg_condition(0, WATCHER)
    conn.send(message_bus.AddMatch(rule))
    watcher = DBusAddress("/StatusNotifierWatcher", bus_name=WATCHER, interface=WATCHER)

    def register():
        conn.send(new_method_call(watcher, "RegisterStatusNotifierItem", "s", (name,)))

    register()
    next_poll = time.monotonic() + POLL_S
    while True:
        try:
            msg = conn.receive(timeout=max(0.0, next_poll - time.monotonic()))
        except TimeoutError:
            msg = None
        if msg is not None:
            h = msg.header
            if h.message_type == MessageType.method_call:
                f = h.fields
                try:
                    sig, body = item.handle(f.get(HeaderFields.path, ""), f.get(HeaderFields.interface, ""),
                                            f.get(HeaderFields.member, ""), msg.body)
                    reply = new_method_return(msg, sig, body)
                except (KeyError, IndexError, TypeError) as e:
                    reply = new_error(msg, "org.freedesktop.DBus.Error.UnknownMethod", "s", (str(e),))
                except Exception as e:  # noqa: BLE001  a bug here must not kill the icon
                    import traceback
                    traceback.print_exc()
                    reply = new_error(msg, "org.freedesktop.DBus.Error.Failed", "s", (str(e),))
                if not h.flags & MessageFlag.no_reply_expected:
                    conn.send(reply)
            elif (h.message_type == MessageType.signal and h.fields.get(HeaderFields.member) == "NameOwnerChanged"
                  and msg.body[0] == WATCHER and msg.body[2]):
                register()
        if time.monotonic() >= next_poll:
            next_poll = time.monotonic() + POLL_S
            for path, iface, member, (sig, body) in item.refresh():
                conn.send(new_signal(DBusAddress(path, interface=iface), member, sig, body))
            if controller.should_exit():
                break
    conn.close()
