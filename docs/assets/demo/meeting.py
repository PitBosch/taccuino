"""Invented meeting used by the demo (fake people, fake project): (speaker label, text)."""
LINES = [
    ("Me", "Okay, everyone's here. Let's lock the Northwind launch plan."),
    ("Call A", "Quick status: beta crashes are down to two, both on Android 12."),
    ("Call B", "Marketing needs a final date. Can we commit to March 18th?"),
    ("Me", "I think so. Sam, what's still blocking us?"),
    ("Call A", "Just the payment flow, Alex. The fix ships Friday."),
    ("Me", "Then we submit by March 10th. Priya, press kit on the 11th?"),
    ("Call B", "Yes, and I'll draft the announcement email by Monday."),
    ("Me", "Decision made: launch March 18th, submit by the 10th. Thanks all."),
]
# the live worker would name the voices once the text makes it clear: line index -> {label: name}
NAMES = {4: {"Call A": "Sam"}, 6: {"Call B": "Priya"}}
