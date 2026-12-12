"""Invented meeting used by the demo (fake people, fake project): (speaker label, text)."""
LINES = [
    ("Me", "Okay, everyone's here. Let's lock the Northwind launch plan."),
    ("Call A", "Quick status: beta crashes are down to two, both on Android 12."),
    ("Call B", "Marketing needs a final date. Can we commit to March 18th?"),
    ("Me", "I think so. Sam, what's still blocking us?"),
    ("Call A", "Just the payment flow, Alex. The fix ships Friday."),
    ("Me", "Good. Priya, when does the press kit go out?"),
    ("Call B", "March 11th, and I'll draft the announcement email by Monday."),
    ("Call A", "One risk: app store review can take up to five days."),
    ("Me", "Then we submit by March 10th. Sam, can you own the submission?"),
    ("Call A", "Yes, I'll submit on the 10th and ping everyone when approved."),
    ("Me", "Decision made: launch March 18th, submit by the 10th. Thanks all."),
]
# the live worker would name the voices once the text makes it clear: line index -> {label: name}
NAMES = {4: {"Call A": "Sam"}, 6: {"Call B": "Priya"}}
T_FIRST = 1.2   # first line, seconds after the call starts
STEP = 1.5      # seconds between lines
SPEED = 10      # one real second = 10 s of meeting (compressed for the demo)

# what is typed in the console bar during the call (see demo.tape)
QUESTION = "what did Sam say about the crashes?"
NOTE = "payment fix feels tight"
