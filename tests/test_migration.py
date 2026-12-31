import shutil
from pathlib import Path
import pytest
from PyQt5.QtCore import QCoreApplication
from config import Config
from memory.embedder import HashEmbedder
from memory.memory_system import MemorySystem

OLD = Path("/home/claude/old/alice_memory.db")


def test_recent_turns_do_not_hide_a_saved_note(tmp_path):
    memory = MemorySystem(Config(data_dir=tmp_path), embedder=HashEmbedder())
    try:
        note_id = memory.remember_note("blue notebook on the kitchen shelf")
        recent = {memory.add_turn("user", "blue notebook").id for _ in range(12)}
        assert memory.embedder_ready.wait(5) and memory.wait_until_idle()
        for filters in ({"types": ("note",)}, {"exclude_turn_ids": recent}):
            hits = memory.recall("blue notebook", top_k=1, min_score=0.2, **filters)
            assert [hit.id for hit in hits] == [note_id]
    finally:
        memory.close()

@pytest.mark.skipif(not OLD.exists(), reason="original DB not available")
def test_old_db_migrates(tmp_path):
    app = QCoreApplication.instance() or QCoreApplication([])
    shutil.copy(OLD, tmp_path / "alice_memory.db")
    m = MemorySystem(Config(data_dir=tmp_path), embedder=HashEmbedder())
    assert m.embedder_ready.wait(5); m.wait_until_idle()
    c = m.counts()
    print(c)
    assert c["turns"] >= 6
    m.close()
