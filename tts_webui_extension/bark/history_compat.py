"""The two helpers of the old History tab that Bark uses.

tts_webui.history_tab (the Gradio History tab) is gone from the Go-core app, so importing from it made the engine exit
before it was ready. They are taken from there when it exists (an older app), else:

- save_to_favorites(folder_root): the core's history bridge copies the generation folder into favorites/ and answers the
  "Saved" button (the same thing the History page does).
- generate_relative_date(date): "3 days ago", the text of the Voices table's "when" column.
"""

import datetime

try:
    from tts_webui.history_tab.save_to_favorites import save_to_favorites
except ImportError:

    def save_to_favorites(folder_root):
        from tts_webui.core_bridge import bridge

        return bridge.history.copy(folder_root, "favorites")


try:
    from tts_webui.history_tab.generate_relative_date import generate_relative_date
except ImportError:

    def generate_relative_date(date: datetime.datetime) -> str:
        seconds = int((datetime.datetime.now() - date).total_seconds())
        if seconds < 0:
            return "in the future"
        for unit, size in (
            ("year", 365 * 24 * 3600),
            ("month", 30 * 24 * 3600),
            ("day", 24 * 3600),
            ("hour", 3600),
            ("minute", 60),
        ):
            n = seconds // size
            if n >= 1:
                return f"{n} {unit}{'s' if n != 1 else ''} ago"
        return "just now"
