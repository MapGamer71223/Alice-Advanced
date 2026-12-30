from enum import Enum, auto


class Mode(Enum):
    CHAT = auto()
    VOICE = auto()
    DEBUG = auto()
    MEMORY = auto()