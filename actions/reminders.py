"""Local scheduling and spoken briefings."""
from datetime import datetime, timedelta
import re


def schedule(memory, label, when):
    label = label.strip()
    if not label:
        return "What should I remind you to do?"
    now = datetime.now()
    when = when.strip().lower().replace("a.m.", "am").replace("p.m.", "pm").replace("a.m", "am").replace("p.m", "pm")
    daily = when.startswith("every day ")
    relative = re.fullmatch(r"in (\d+(?:\.\d+)?) minutes?", when)
    clock = re.fullmatch(r"(?:(today|tomorrow|every day) )?at (\d{1,2})(?::(\d{2}))?\s*(am|pm)?", when)
    if relative:
        minutes = float(relative[1])
        if not 0 < minutes <= 525600:
            return "Choose a delay of up to one year."
        due = now + timedelta(minutes=minutes)
    elif clock:
        day, hour, minute, period = clock.groups()
        hour, minute = int(hour), int(minute or 0)
        if minute > 59 or hour > 23 or (period and not 1 <= hour <= 12):
            return "Please give me a valid local time, like 4:30 PM."
        if not period and 1 <= hour <= 12 and ":" not in when:
            return "Please include AM or PM, or use a 24-hour time like 16:00."
        if period:
            hour = hour % 12 + (12 if period == "pm" else 0)
        due = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if day == "tomorrow" or (due <= now and day != "today"):
            due += timedelta(days=1)
        if due <= now:
            return "That time has already passed today. Try tomorrow or a later time."
    else:
        return "Try 'remind me tomorrow at 9 AM to call Alex' or 'remind me every day at 6 PM to stretch'."
    reminder_id = memory.add_reminder(label, due.timestamp(), daily)
    timing = due.strftime("%I:%M %p").lstrip("0")
    day = "every day" if daily else due.strftime("%A, %B %d")
    return f"Reminder {reminder_id} set for {day} at {timing}: {label}."


def agenda(memory, briefing=False):
    now = datetime.now()
    rows = memory.pending_reminders()
    if briefing:
        rows = [row for row in rows if datetime.fromtimestamp(row[2]).date() <= now.date()]
    intro = now.strftime("It's %A, %B %d. ") if briefing else ""
    if not rows:
        return intro + ("You have no reminders due today." if briefing else "You have no pending reminders.")
    lines = []
    visible = rows[:3] if briefing else rows
    for reminder_id, label, due, daily in visible:
        local = datetime.fromtimestamp(due)
        if briefing:
            when = local.strftime("%I:%M %p").lstrip("0")
            lines.append(f"Overdue: {label}." if local < now else f"At {when}, {label}.")
            continue
        when = local.strftime("%b %d at %I:%M %p")
        repeat = ", daily" if daily else ""
        lines.append(f"Reminder {reminder_id}, {when}{repeat}: {label}.")
    if briefing and len(rows) > 3:
        lines.append(f"You have {len(rows) - 3} more. Ask me to list reminders for the rest.")
    return intro + " ".join(lines)
