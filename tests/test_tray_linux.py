"""Linux tray (StatusNotifierItem + dbusmenu over D-Bus): the data side everywhere, the real bus where dbus-daemon and
jeepney exist (a private bus: the desktop's own tray is never touched)."""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

from taccuino.platforms.linux import tray as ltray
from taccuino.tray import TrayController

HAS_JEEPNEY = importlib.util.find_spec("jeepney") is not None


def controller(state: dict | None, tmp: str) -> TrayController:
    box = {"state": state}
    c = TrayController(tmp, read_state=lambda: box["state"], control_path=Path(tmp) / "control")
    c.box = box
    return c


class TrayItemData(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.opened = []
        self.c = controller({"pid": 1, "mic_users": ["Zoom (zoom)"]}, self.tmp)
        self.item = ltray.TrayItem(self.c, open_folder=self.opened.append)

    def test_icon_pixels_are_argb_network_order(self):
        px = ltray.icon_pixels(ltray.COLORS["recording"], 8)
        self.assertEqual(len(px), 8 * 8 * 4)
        self.assertEqual(px[0:4], bytes(4))                        # corner transparent
        centre = px[(4 * 8 + 4) * 4:(4 * 8 + 4) * 4 + 4]
        self.assertEqual(tuple(centre), (255, 220, 38, 38))        # A, R, G, B

    def test_properties_follow_the_state(self):
        sig, (props,) = self.item.handle(ltray.SNI_PATH, ltray.PROPS_IFACE, "GetAll", (ltray.SNI_IFACE,))
        self.assertEqual(sig, "a{sv}")
        self.assertEqual(props["ToolTip"][1][3], "listening")
        self.assertEqual(props["Menu"], ("o", "/MenuBar"))
        w, h, data = props["IconPixmap"][1][0]
        mid = (h // 2 * w + w // 2) * 4
        self.assertEqual(tuple(data[mid + 1:mid + 4]), ltray.COLORS["listening"])
        self.assertEqual(self.item.handle(ltray.SNI_PATH, ltray.PROPS_IFACE, "Get", (ltray.SNI_IFACE, "Status")),
                         ("v", (("s", "Active"),)))

    def test_layout_lists_the_controller_menu(self):
        sig, (rev, (root, props, kids)) = self.item.handle(ltray.MENU_PATH, ltray.MENU_IFACE, "GetLayout", (0, -1, []))
        self.assertEqual((sig, root, props["children-display"]), ("u(ia{sv}av)", 0, ("s", "submenu")))
        labels = {k[1][1]["label"][1]: k[1][1]["enabled"][1] for k in kids}
        self.assertEqual(labels, {"Pause 1 hour": True, "Skip this call": True, "Resume": False,
                                  "Open notes folder": True, "Quit Taccuino": True})

    def ids(self):
        return {it.id: i for i, it in enumerate(self.item.items, 1)}

    def test_clicks_write_the_control_file_or_open_the_folder(self):
        self.item.handle(ltray.MENU_PATH, ltray.MENU_IFACE, "Event", (self.ids()["skip"], "clicked", ("s", ""), 0))
        self.assertEqual((Path(self.tmp) / "control").read_text(), "skip")
        self.item.handle(ltray.MENU_PATH, ltray.MENU_IFACE, "EventGroup",
                         ([(self.ids()["open"], "clicked", ("s", ""), 0)],))
        self.assertEqual(self.opened, [Path(self.tmp)])

    def test_disabled_item_does_nothing(self):
        self.item.handle(ltray.MENU_PATH, ltray.MENU_IFACE, "Event", (self.ids()["resume"], "clicked", ("s", ""), 0))
        self.assertFalse((Path(self.tmp) / "control").exists())

    def test_refresh_signals_only_on_change(self):
        self.assertEqual(self.item.refresh(), [])
        self.c.box["state"] = {"pid": 1, "recording": True, "since": time.time(), "mic_users": ["Zoom (zoom)"]}
        members = [s[2] for s in self.item.refresh()]
        self.assertEqual(members, ["NewIcon", "NewToolTip"])        # same menu items enabled: no new layout
        self.c.box["state"] = {"pid": 1, "paused": True, "pause_until": None}
        sigs = self.item.refresh()
        self.assertIn("LayoutUpdated", [s[2] for s in sigs])
        self.assertEqual(self.item.revision, 2)

    def test_unsupported_without_bus(self):
        with mock.patch.object(ltray, "tray_supported", False):
            with self.assertRaises(SystemExit):
                ltray.run_tray(None)

    def test_unknown_method(self):
        with self.assertRaises(KeyError):
            self.item.handle(ltray.MENU_PATH, ltray.MENU_IFACE, "Nope", ())

    @unittest.skipUnless(HAS_JEEPNEY, "jeepney")
    def test_every_reply_serialises_with_its_signature(self):
        from jeepney import DBusAddress, new_method_call, new_method_return
        calls = [(ltray.SNI_PATH, ltray.PROPS_IFACE, "GetAll", "s", (ltray.SNI_IFACE,)),
                 (ltray.MENU_PATH, ltray.PROPS_IFACE, "GetAll", "s", (ltray.MENU_IFACE,)),
                 (ltray.SNI_PATH, ltray.PROPS_IFACE, "Get", "ss", (ltray.SNI_IFACE, "ToolTip")),
                 (ltray.SNI_PATH, ltray.INTRO_IFACE, "Introspect", "", ()),
                 (ltray.SNI_PATH, ltray.SNI_IFACE, "Activate", "ii", (0, 0)),
                 (ltray.MENU_PATH, ltray.MENU_IFACE, "GetLayout", "iias", (0, -1, [])),
                 (ltray.MENU_PATH, ltray.MENU_IFACE, "GetLayout", "iias", (2, 0, [])),
                 (ltray.MENU_PATH, ltray.MENU_IFACE, "GetGroupProperties", "aias", ([], [])),
                 (ltray.MENU_PATH, ltray.MENU_IFACE, "GetProperty", "is", (1, "label")),
                 (ltray.MENU_PATH, ltray.MENU_IFACE, "AboutToShow", "i", (0,)),
                 (ltray.MENU_PATH, ltray.MENU_IFACE, "AboutToShowGroup", "ai", ([0],)),
                 (ltray.MENU_PATH, ltray.MENU_IFACE, "EventGroup", "a(isvu)", ([],))]
        for path, iface, member, in_sig, args in calls:
            with self.subTest(member=member, path=path):
                call = new_method_call(DBusAddress(path, bus_name=":1.1", interface=iface), member, in_sig, args)
                call.header.serial = 7  # as if received from the bus
                sig, body = self.item.handle(path, iface, member, args)
                new_method_return(call, sig, body).serialise(serial=1)


def bus_tools() -> bool:
    return HAS_JEEPNEY and shutil.which("dbus-daemon") is not None and sys.platform.startswith("linux")


CHILD = textwrap.dedent('''
    import sys, time
    from pathlib import Path
    from taccuino.platforms.linux import tray
    from taccuino.tray import TrayController
    t0 = time.time()
    class Fake(TrayController):
        def should_exit(self, now=None):
            return time.time() - t0 > float(sys.argv[2])
    c = Fake(sys.argv[1], read_state=lambda: {"pid": 1, "mic_users": ["Zoom (zoom)"]},
             control_path=Path(sys.argv[1]) / "control")
    tray.run_tray(c)
    print("tray ok")
''')


@unittest.skipUnless(bus_tools(), "needs dbus-daemon and jeepney on Linux")
class TrayOnRealBus(unittest.TestCase):
    """A private session bus with a fake StatusNotifierWatcher: registration, properties, menu and a click."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.bus = subprocess.Popen(["dbus-daemon", "--session", "--nofork", "--print-address=1"],
                                    stdout=subprocess.PIPE, text=True)
        self.addCleanup(self.bus.stdout.close)
        self.addCleanup(self.bus.wait)
        self.addCleanup(self.bus.kill)
        self.addr = self.bus.stdout.readline().strip()

    def test_registers_answers_and_forwards_a_click(self):
        from jeepney import DBusAddress, MessageType, new_method_call, new_method_return, message_bus
        from jeepney.io.blocking import open_dbus_connection
        conn = open_dbus_connection(self.addr)
        self.addCleanup(conn.close)
        conn.send_and_get_reply(message_bus.RequestName(ltray.WATCHER))   # we are the watcher
        env = {**os.environ, "DBUS_SESSION_BUS_ADDRESS": self.addr}
        child = subprocess.Popen([sys.executable, "-c", CHILD, self.tmp, "8"], env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: child.poll() is None and (child.kill(), child.communicate()))

        deadline = time.time() + 10
        name = None
        while name is None and time.time() < deadline:   # wait for RegisterStatusNotifierItem
            msg = conn.receive(timeout=deadline - time.time())
            if msg.header.message_type == MessageType.method_call:
                self.assertEqual(msg.header.fields[3], "RegisterStatusNotifierItem")  # 3 = member
                name = msg.body[0]
                conn.send(new_method_return(msg))
        self.assertTrue(name and name.startswith("org.kde.StatusNotifierItem-"), name)

        sni = DBusAddress(ltray.SNI_PATH, bus_name=name, interface=ltray.PROPS_IFACE)
        props = conn.send_and_get_reply(new_method_call(sni, "GetAll", "s", (ltray.SNI_IFACE,)), timeout=5).body[0]
        self.assertEqual(props["Id"], ("s", "taccuino"))
        self.assertEqual(props["ToolTip"][1][3], "listening")

        menu = DBusAddress(ltray.MENU_PATH, bus_name=name, interface=ltray.MENU_IFACE)
        _rev, (_root, _props, kids) = conn.send_and_get_reply(
            new_method_call(menu, "GetLayout", "iias", (0, -1, [])), timeout=5).body
        skip = next(k[1][0] for k in kids if k[1][1]["label"][1] == "Skip this call")
        conn.send_and_get_reply(new_method_call(menu, "Event", "isvu", (skip, "clicked", ("s", ""), 0)), timeout=5)
        self.assertEqual((Path(self.tmp) / "control").read_text(), "skip")

        out, err = child.communicate(timeout=20)
        self.assertEqual(child.returncode, 0, err[-2000:])
        self.assertIn("tray ok", out)


if __name__ == "__main__":
    unittest.main()
