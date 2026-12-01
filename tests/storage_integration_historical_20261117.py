import sqlite3
import tempfile
import unittest
from pathlib import Path

from voxintel.memory.conversation_memory import ConversationMemory
from voxintel.database.conversation_database import ConversationDatabase
from voxintel.knowledge_graph.knowledge_graph import KnowledgeGraph


class StorageIntegrationTests(unittest.TestCase):

    def test_memory_persistence(self):
        with tempfile.TemporaryDirectory() as folder:
            memory_path = Path(folder) / "test_memory.json"
            memory = ConversationMemory(file_path=str(memory_path))

            memory.add_conversation(
                speaker="Speaker 1",
                text="Meeting tomorrow at 10 AM",
                language="English",
                events=[{"type": "Meeting", "text": "Meeting tomorrow"}],
            )

            entries = memory.get_all_conversations()
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["text"], "Meeting tomorrow at 10 AM")

            # Verify that the saved entry can be loaded again.
            reloaded = ConversationMemory(file_path=str(memory_path))
            self.assertEqual(len(reloaded.get_all_conversations()), 1)

    def test_database_save_and_retrieval(self):
        with tempfile.TemporaryDirectory() as folder:
            db_path = Path(folder) / "test_voxintel.db"
            database = ConversationDatabase(db_path=str(db_path))

            transcript = "Meeting tomorrow at 10 AM"
            events = [{"type": "Meeting", "text": transcript}]

            database.save_conversation(
                transcript=transcript,
                language="English",
                speaker="Speaker 1",
                events=events,
            )

            conn = sqlite3.connect(db_path)
            try:
                rows = conn.execute(
                    "SELECT transcript, language, speaker, sentiment "
                    "FROM conversations"
                ).fetchall()
            finally:
                conn.close()

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][0], transcript)
            self.assertEqual(rows[0][1], "English")
            self.assertEqual(rows[0][2], "Speaker 1")
            self.assertIn(rows[0][3], ["Positive", "Neutral", "Negative"])

    def test_knowledge_graph_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            db_path = Path(folder) / "test_graph.db"
            database = ConversationDatabase(db_path=str(db_path))

            database.save_conversation(
                transcript="Meeting tomorrow at 10 AM",
                language="English",
                speaker="Speaker 1",
                events=[{"type": "Meeting", "text": "Meeting tomorrow"}],
            )

            graph = KnowledgeGraph(db_path=str(db_path))
            graph.build_graph()

            node_ids = [node["id"] for node in graph.nodes]
            node_id_set = set(node_ids)

            self.assertGreater(len(graph.nodes), 0)
            self.assertEqual(len(node_ids), len(node_id_set))

            for edge in graph.relationships:
                self.assertIn(edge["source"], node_id_set)
                self.assertIn(edge["target"], node_id_set)


if __name__ == "__main__":
    unittest.main()
