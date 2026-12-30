"""Built-in tools. Local, allowlisted, never through a shell."""
from __future__ import annotations

import difflib
import logging
import os
import re
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime
from typing import Callable, Dict, List, Optional
from urllib.parse import quote_plus, urlparse

from actions.registry import Tool, ToolRegistry
from actions.reminders import agenda, schedule

_LOG = logging.getLogger(__name__)

SITE_ALIASES: Dict[str, str] = {
    "youtube": "https://www.youtube.com", "google": "https://www.google.com", "gmail": "https://mail.google.com",
    "github": "https://github.com", "reddit": "https://www.reddit.com", "wikipedia": "https://www.wikipedia.org",
    "maps": "https://maps.google.com", "google maps": "https://maps.google.com", "drive": "https://drive.google.com",
    "google drive": "https://drive.google.com", "twitter": "https://x.com", "x": "https://x.com",
    "netflix": "https://www.netflix.com", "spotify": "https://open.spotify.com", "linkedin": "https://www.linkedin.com",
    "stack overflow": "https://stackoverflow.com", "stackoverflow": "https://stackoverflow.com",
    "chatgpt": "https://chatgpt.com", "claude": "https://claude.ai", "whatsapp": "https://web.whatsapp.com",
    "amazon": "https://www.amazon.in", "flipkart": "https://www.flipkart.com",
}

SEARCH_URLS: Dict[str, str] = {
    "google": "https://www.google.com/search?q={q}",
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={q}",
    "github": "https://github.com/search?q={q}",
    "maps": "https://www.google.com/maps/search/{q}",
}

APP_SYNONYMS = {"calc": "calculator", "file explorer": "explorer", "files": "explorer", "my computer": "explorer",
                "notes": "notepad", "text editor": "notepad", "settings": "settings",
                "paint": "paint", "command prompt": "terminal"}


def default_apps() -> Dict[str, list]:
    if sys.platform.startswith("win"):
        return {"notepad": ["notepad.exe"], "calculator": ["calc.exe"], "paint": ["mspaint.exe"],
                "explorer": ["explorer.exe"], "task manager": ["taskmgr.exe"], "settings": ["uri:ms-settings:"],
                "snipping tool": ["snippingtool.exe"]}
    if sys.platform == "darwin":
        return {"calculator": ["open", "-a", "Calculator"], "notes": ["open", "-a", "Notes"],
                "terminal": ["open", "-a", "Terminal"], "explorer": ["open", "."]}
    return {"calculator": ["gnome-calculator"], "explorer": ["xdg-open", "."], "terminal": ["x-terminal-emulator"]}


class AppLauncher:
    def __init__(self, extra: Optional[dict] = None):
        self.apps = {**default_apps(), **{k.lower(): v for k, v in (extra or {}).items()}}

    def resolve(self, name: str) -> Optional[str]:
        n = re.sub(r"^(the|my)\s+", "", name.strip().lower())
        n = APP_SYNONYMS.get(n, n)
        if n in self.apps:
            return n
        close = difflib.get_close_matches(n, self.apps.keys(), n=1, cutoff=0.82)
        return close[0] if close else None

    def launch(self, name: str) -> str:
        key = self.resolve(name)
        if key is None:
            return f"I'm not allowed to launch '{name}'. Allowed apps: {', '.join(sorted(self.apps))}."
        argv = self.apps[key]
        try:
            if argv and isinstance(argv[0], str) and argv[0].startswith("uri:"):
                os.startfile(argv[0][4:])                                   # Windows only
            else:
                subprocess.Popen(argv, shell=False, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            return f"{key} doesn't seem to be installed."
        except Exception as exc:
            return f"Couldn't open {key}: {exc}"
        return f"Opening {key}."


def normalize_url(target: str) -> Optional[str]:
    """Return a safe http(s) URL for a site name or domain, else None."""
    t = target.strip().lower().strip(".,!?\"'")
    t = re.sub(r"^(the|my)\s+", "", t)
    t = re.sub(r"\s+(website|site|page|app|dot com)$", "", t)
    if t in SITE_ALIASES:
        return SITE_ALIASES[t]
    if re.match(r"^https?://", t):
        url = t
    elif re.match(r"^[a-z0-9-]+(\.[a-z0-9-]+)+(/\S*)?$", t):
        url = "https://" + t
    else:
        return None
    parsed = urlparse(url)
    return url if parsed.scheme in ("http", "https") and parsed.netloc else None


def build_default_registry(config, memory, on_timer: Callable[[str], None]) -> ToolRegistry:
    reg = ToolRegistry()
    launcher = AppLauncher(getattr(config, "apps", None))
    reg.launcher = launcher
    timers: List[threading.Timer] = []
    reg.timers = timers

    def open_website(target: str) -> str:
        url = normalize_url(target)
        if url is None:
            return f"'{target}' isn't a website I recognise. Try web_search instead."
        webbrowser.open(url)
        return f"Opening {urlparse(url).netloc.replace('www.', '')}."

    def web_search(query: str, site: str = "google") -> str:
        site = (site or "google").lower()
        tmpl = SEARCH_URLS.get(site, SEARCH_URLS["google"])
        webbrowser.open(tmpl.format(q=quote_plus(query)))
        return f"Searching {site if site in SEARCH_URLS else 'google'} for {query}."

    def open_app(name: str) -> str:
        return launcher.launch(name)

    def get_time() -> str:
        now = datetime.now().astimezone()
        return now.strftime("It's %I:%M %p on %A, %B %d, %Y.").replace(" 0", " ", 1)

    def system_status() -> str:
        import psutil
        out = (f"CPU is at {psutil.cpu_percent(interval=0.3):.0f} percent and memory is "
               f"{psutil.virtual_memory().percent:.0f} percent used.")
        try:
            b = psutil.sensors_battery()
            if b is not None:
                out += f" Battery is at {b.percent:.0f} percent{', charging' if b.power_plugged else ''}."
        except Exception:
            pass
        return out

    def set_timer(minutes: float, label: str = "") -> str:
        if not 0 < minutes <= 24 * 60:
            return "A timer must be between a few seconds and 24 hours."
        label = (label or "").strip() or "timer"
        t = threading.Timer(minutes * 60, on_timer, args=(label,))
        t.daemon = True
        t.start()
        timers.append(t)
        return f"Okay, {label} set for {minutes:g} minute{'s' if minutes != 1 else ''}."

    def remember(text: str) -> str:
        memory.remember_note(text)
        return "Got it, I'll remember that."

    def forget(text: str) -> str:
        removed = memory.forget_note_like(text, min_score=0.45)
        if removed:
            return f"Okay, I've forgotten: {removed}"
        return "Okay, forgotten." if memory.forget_fact(text) else "I couldn't find anything matching that."

    s = {"type": "string"}
    reg.register(Tool("set_reminder", "Schedule a local reminder. Use 'in N minutes', 'tomorrow at 9 AM', or 'every day at 6 PM'.",
                      lambda label, when: schedule(memory, label, when),
                      {"type": "object", "properties": {"label": s, "when": s}, "required": ["label", "when"]}))
    reg.register(Tool("daily_briefing", "Read today's date and the first three due reminders.", lambda: agenda(memory, True)))
    reg.register(Tool("list_reminders", "List pending reminders with their IDs.", lambda: agenda(memory)))
    reg.register(Tool("cancel_reminder", "Cancel the reminder with the given ID.",
                      lambda reminder_id: "Reminder cancelled." if memory.cancel_reminder(reminder_id) else "No pending reminder has that number.",
                      {"type": "object", "properties": {"reminder_id": {"type": "integer"}}, "required": ["reminder_id"]}))
    reg.register(Tool("open_website", "Open a website in the browser (site name like 'youtube' or a domain).",
                      open_website, {"type": "object", "properties": {"target": s}, "required": ["target"]}))
    reg.register(Tool("web_search", "Search the web, YouTube, Wikipedia, GitHub or Maps in the browser.",
                      web_search, {"type": "object", "properties": {"query": s, "site": s}, "required": ["query"]}))
    reg.register(Tool("open_app", "Launch an allowlisted desktop app such as notepad or calculator.",
                      open_app, {"type": "object", "properties": {"name": s}, "required": ["name"]}))
    reg.register(Tool("get_time", "Get the current local date and time.", get_time))
    reg.register(Tool("system_status", "Report CPU, memory and battery status.", system_status))
    reg.register(Tool("set_timer", "Start a countdown timer that speaks when done.", set_timer,
                      {"type": "object", "properties": {"minutes": {"type": "number"}, "label": s}, "required": ["minutes"]}))
    reg.register(Tool("remember", "Save something the user explicitly asked you to remember.", remember,
                      {"type": "object", "properties": {"text": s}, "required": ["text"]}))
    reg.register(Tool("forget", "Delete a remembered note or fact the user asked you to forget.", forget,
                      {"type": "object", "properties": {"text": s}, "required": ["text"]}))
    return reg
