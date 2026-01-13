# utils/session_manager.py
# SQLite-based session persistence for chat history and context
import sqlite3
import json
import uuid
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

def convert_numpy_to_list(obj):
    """Recursively convert numpy arrays to lists for JSON serialization"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_to_list(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_to_list(item) for item in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    else:
        return obj

class SessionManager:
    """Manage persistent chat sessions using SQLite"""
    
    def __init__(self, db_path: str = "temp_data/chat_sessions.db"):
        """Initialize SessionManager with SQLite database"""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
    
    def _init_database(self):
        """Create tables if they don't exist"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Sessions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                started_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                last_active DATETIME DEFAULT CURRENT_TIMESTAMP,
                user_id TEXT DEFAULT 'default'
            )
        """)
        
        # Messages table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                type TEXT,
                company TEXT,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id)
            )
        """)
        
        # Context table (stores last prediction, SHAP, features, etc.)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS context (
                session_id TEXT PRIMARY KEY,
                last_company_name TEXT,
                last_prediction_result TEXT,
                last_shap_data TEXT,
                last_features TEXT,
                analysis_count INTEGER DEFAULT 0,
                rag_queries TEXT,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id)
            )
        """)
        
        # Create indexes for faster queries
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_active ON sessions(last_active)")
        
        conn.commit()
        conn.close()
        print(f"✅ SessionManager initialized: {self.db_path}")
    
    def create_session(self, user_id: str = "default") -> str:
        """Create a new session and return session_id"""
        session_id = str(uuid.uuid4())
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO sessions (session_id, user_id, started_at, last_active)
            VALUES (?, ?, ?, ?)
        """, (session_id, user_id, datetime.now(), datetime.now()))
        
        # Initialize empty context
        cursor.execute("""
            INSERT INTO context (session_id, last_company_name, last_prediction_result, 
                                last_shap_data, last_features, analysis_count, rag_queries)
            VALUES (?, NULL, NULL, NULL, NULL, 0, '[]')
        """, (session_id,))
        
        conn.commit()
        conn.close()
        print(f"✅ Created new session: {session_id}")
        return session_id
    
    def get_or_create_session(self, session_id: Optional[str] = None, user_id: str = "default") -> str:
        """Get existing session or create new one"""
        if session_id:
            # Check if session exists
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT session_id FROM sessions WHERE session_id = ?", (session_id,))
            exists = cursor.fetchone()
            conn.close()
            
            if exists:
                self._update_last_active(session_id)
                return session_id
        
        # Create new session
        return self.create_session(user_id)
    
    def _update_last_active(self, session_id: str):
        """Update last_active timestamp"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE sessions SET last_active = ? WHERE session_id = ?
        """, (datetime.now(), session_id))
        conn.commit()
        conn.close()
    
    def save_message(self, session_id: str, role: str, content: str, 
                     msg_type: Optional[str] = None, company: Optional[str] = None):
        """Save a message to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO messages (session_id, role, content, type, company, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (session_id, role, content, msg_type, company, datetime.now()))
        
        conn.commit()
        conn.close()
        self._update_last_active(session_id)
    
    def get_messages(self, session_id: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve messages for a session"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        query = """
            SELECT role, content, type, company, timestamp 
            FROM messages 
            WHERE session_id = ? 
            ORDER BY timestamp ASC
        """
        
        if limit:
            query += f" LIMIT {limit}"
        
        cursor.execute(query, (session_id,))
        rows = cursor.fetchall()
        conn.close()
        
        messages = []
        for row in rows:
            msg = {
                "role": row[0],
                "content": row[1]
            }
            if row[2]:  # type
                msg["type"] = row[2]
            if row[3]:  # company
                msg["company"] = row[3]
            if row[4]:  # timestamp
                msg["timestamp"] = row[4]
            messages.append(msg)
        
        return messages
    
    def save_context(self, session_id: str, context: Dict[str, Any]):
        """Save context (last prediction, SHAP, features, etc.)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Convert numpy arrays to lists before JSON serialization
        last_prediction = convert_numpy_to_list(context.get("last_prediction_result")) if context.get("last_prediction_result") else None
        last_shap = convert_numpy_to_list(context.get("last_shap_data")) if context.get("last_shap_data") else None
        last_features = convert_numpy_to_list(context.get("last_features")) if context.get("last_features") else None
        rag_queries = convert_numpy_to_list(context.get("rag_queries", []))
        
        # Serialize to JSON
        last_prediction = json.dumps(last_prediction) if last_prediction else None
        last_shap = json.dumps(last_shap) if last_shap else None
        last_features = json.dumps(last_features) if last_features else None
        rag_queries = json.dumps(rag_queries)
        
        cursor.execute("""
            INSERT OR REPLACE INTO context 
            (session_id, last_company_name, last_prediction_result, last_shap_data, 
             last_features, analysis_count, rag_queries, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id,
            context.get("last_company_name"),
            last_prediction,
            last_shap,
            last_features,
            context.get("analysis_count", 0),
            rag_queries,
            datetime.now()
        ))
        
        conn.commit()
        conn.close()
        self._update_last_active(session_id)
    
    def get_context(self, session_id: str) -> Dict[str, Any]:
        """Retrieve context for a session"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT last_company_name, last_prediction_result, last_shap_data, 
                   last_features, analysis_count, rag_queries
            FROM context WHERE session_id = ?
        """, (session_id,))
        
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            return {
                "last_company_name": None,
                "last_prediction_result": None,
                "last_shap_data": None,
                "last_features": None,
                "analysis_count": 0,
                "rag_queries": []
            }
        
        # Deserialize JSON fields
        return {
            "last_company_name": row[0],
            "last_prediction_result": json.loads(row[1]) if row[1] else None,
            "last_shap_data": json.loads(row[2]) if row[2] else None,
            "last_features": json.loads(row[3]) if row[3] else None,
            "analysis_count": row[4] or 0,
            "rag_queries": json.loads(row[5]) if row[5] else []
        }
    
    def list_sessions(self, user_id: str = "default", limit: int = 10) -> List[Dict[str, Any]]:
        """List recent sessions for a user"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT s.session_id, s.started_at, s.last_active, c.last_company_name,
                   (SELECT COUNT(*) FROM messages WHERE session_id = s.session_id) as msg_count
            FROM sessions s
            LEFT JOIN context c ON s.session_id = c.session_id
            WHERE s.user_id = ?
            ORDER BY s.last_active DESC
            LIMIT ?
        """, (user_id, limit))
        
        rows = cursor.fetchall()
        conn.close()
        
        sessions = []
        for row in rows:
            sessions.append({
                "session_id": row[0],
                "started_at": row[1],
                "last_active": row[2],
                "last_company": row[3],
                "message_count": row[4]
            })
        
        return sessions
    
    def delete_session(self, session_id: str):
        """Delete a session and all related data"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        cursor.execute("DELETE FROM context WHERE session_id = ?", (session_id,))
        cursor.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        
        conn.commit()
        conn.close()
        print(f"🗑️ Deleted session: {session_id}")
    
    def clear_old_sessions(self, days: int = 30):
        """Delete sessions older than N days"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            DELETE FROM messages WHERE session_id IN (
                SELECT session_id FROM sessions 
                WHERE julianday('now') - julianday(last_active) > ?
            )
        """, (days,))
        
        cursor.execute("""
            DELETE FROM context WHERE session_id IN (
                SELECT session_id FROM sessions 
                WHERE julianday('now') - julianday(last_active) > ?
            )
        """, (days,))
        
        cursor.execute("""
            DELETE FROM sessions 
            WHERE julianday('now') - julianday(last_active) > ?
        """, (days,))
        
        deleted = cursor.rowcount
        conn.commit()
        conn.close()
        print(f"🗑️ Cleared {deleted} old sessions (>{days} days)")
    
    def export_session(self, session_id: str) -> Dict[str, Any]:
        """Export entire session as JSON (for backup/analysis)"""
        messages = self.get_messages(session_id)
        context = self.get_context(session_id)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT started_at, last_active, user_id 
            FROM sessions WHERE session_id = ?
        """, (session_id,))
        session_info = cursor.fetchone()
        conn.close()
        
        if not session_info:
            return None
        
        return {
            "session_id": session_id,
            "started_at": session_info[0],
            "last_active": session_info[1],
            "user_id": session_info[2],
            "messages": messages,
            "context": context
        }
