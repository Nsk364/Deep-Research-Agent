"""
Conversation context management for interactive research sessions.

This module maintains conversation history, context, and provides
intelligent follow-up question handling with session persistence.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
import pickle
import hashlib

from .data_models import ResearchResult, ConversationContext


@dataclass
class ConversationTurn:
    """Represents a single turn in a conversation."""
    
    query: str
    response: str
    confidence_score: float
    sources_count: int
    reasoning_steps: List[str]
    timestamp: datetime
    session_id: str
    turn_id: str = field(default="")
    
    def __post_init__(self):
        if not self.turn_id:
            # Generate unique turn ID
            content = f"{self.query}_{self.timestamp.isoformat()}"
            self.turn_id = hashlib.md5(content.encode()).hexdigest()[:8]


@dataclass
class ConversationSession:
    """Represents a complete conversation session."""
    
    session_id: str
    turns: List[ConversationTurn] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    last_activity: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_turn(self, turn: ConversationTurn):
        """Add a turn to the session."""
        turn.session_id = self.session_id
        self.turns.append(turn)
        self.last_activity = datetime.now()
    
    def get_recent_turns(self, count: int = 5) -> List[ConversationTurn]:
        """Get the most recent turns."""
        return self.turns[-count:] if self.turns else []
    
    def get_context_summary(self) -> str:
        """Get a summary of the conversation context."""
        if not self.turns:
            return ""
        
        recent_queries = [turn.query for turn in self.get_recent_turns(3)]
        return " | ".join(recent_queries)


class ConversationManager:
    """Manages conversation context and session persistence."""
    
    def __init__(self, 
                 storage_path: str = "./storage/conversations",
                 max_session_age_hours: int = 24,
                 max_turns_per_session: int = 50):
        """
        Initialize conversation manager.
        
        Args:
            storage_path: Path to store conversation sessions
            max_session_age_hours: Maximum age of sessions in hours
            max_turns_per_session: Maximum turns per session
        """
        self.storage_path = Path(storage_path)
        self.max_session_age = timedelta(hours=max_session_age_hours)
        self.max_turns_per_session = max_turns_per_session
        
        self.logger = logging.getLogger(__name__)
        
        # Create storage directory
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        # Current session
        self.current_session: Optional[ConversationSession] = None
        
        # Session cache
        self.session_cache: Dict[str, ConversationSession] = {}
        
        # Load existing sessions
        self._load_sessions()
    
    def start_new_session(self, metadata: Dict[str, Any] = None) -> str:
        """
        Start a new conversation session.
        
        Args:
            metadata: Optional session metadata
            
        Returns:
            Session ID
        """
        session_id = self._generate_session_id()
        
        self.current_session = ConversationSession(
            session_id=session_id,
            metadata=metadata or {}
        )
        
        self.session_cache[session_id] = self.current_session
        
        self.logger.info(f"Started new conversation session: {session_id}")
        return session_id
    
    def add_research_result(self, 
                          query: str, 
                          result: ResearchResult) -> ConversationTurn:
        """
        Add a research result to the current session.
        
        Args:
            query: User query
            result: Research result
            
        Returns:
            Created conversation turn
        """
        if not self.current_session:
            self.start_new_session()
        
        # Create conversation turn
        turn = ConversationTurn(
            query=query,
            response=result.response,
            confidence_score=result.confidence_score,
            sources_count=len(result.sources),
            reasoning_steps=result.reasoning_steps,
            timestamp=datetime.now(),
            session_id=self.current_session.session_id
        )
        
        # Add to session
        self.current_session.add_turn(turn)
        
        # Limit session size
        if len(self.current_session.turns) > self.max_turns_per_session:
            # Remove oldest turns
            self.current_session.turns = self.current_session.turns[-self.max_turns_per_session:]
        
        # Save session
        self._save_session(self.current_session)
        
        self.logger.info(f"Added turn to session {self.current_session.session_id}")
        return turn
    
    def get_conversation_context(self, 
                               query: str,
                               context_turns: int = 3) -> ConversationContext:
        """
        Get conversation context for a query.
        
        Args:
            query: Current query
            context_turns: Number of previous turns to include
            
        Returns:
            ConversationContext object
        """
        if not self.current_session:
            return ConversationContext(
                session_id="",
                query_history=[],
                response_history=[],
                context_embeddings=[],
                created_at=datetime.now()
            )
        
        recent_turns = self.current_session.get_recent_turns(context_turns)
        
        return ConversationContext(
            session_id=self.current_session.session_id,
            query_history=[turn.query for turn in recent_turns],
            response_history=[turn.response for turn in recent_turns],
            context_embeddings=[],  # Would need embedding generator to populate
            created_at=self.current_session.created_at
        )
    
    def is_follow_up_query(self, query: str) -> bool:
        """
        Determine if a query is a follow-up to previous conversation.
        
        Args:
            query: Query to analyze
            
        Returns:
            True if likely a follow-up query
        """
        if not self.current_session or not self.current_session.turns:
            return False
        
        # Check for follow-up indicators
        follow_up_indicators = [
            'also', 'additionally', 'furthermore', 'moreover', 'besides',
            'what about', 'how about', 'and what', 'tell me more',
            'expand on', 'elaborate', 'more details', 'follow up'
        ]
        
        query_lower = query.lower()
        
        # Check for explicit follow-up words
        if any(indicator in query_lower for indicator in follow_up_indicators):
            return True
        
        # Check for pronouns that might refer to previous context
        pronouns = ['it', 'this', 'that', 'they', 'them', 'these', 'those']
        if any(pronoun in query_lower.split() for pronoun in pronouns):
            return True
        
        # Check for short queries (likely follow-ups)
        if len(query.split()) <= 3:
            return True
        
        return False
    
    def get_related_context(self, query: str) -> List[ConversationTurn]:
        """
        Get conversation turns related to the current query.
        
        Args:
            query: Current query
            
        Returns:
            List of related conversation turns
        """
        if not self.current_session:
            return []
        
        query_words = set(query.lower().split())
        related_turns = []
        
        for turn in self.current_session.turns:
            turn_words = set(turn.query.lower().split())
            
            # Calculate word overlap
            overlap = len(query_words.intersection(turn_words))
            overlap_ratio = overlap / max(len(query_words), 1)
            
            # Include turns with significant overlap
            if overlap_ratio > 0.3 or overlap >= 2:
                related_turns.append(turn)
        
        # Sort by recency and relevance
        related_turns.sort(key=lambda t: t.timestamp, reverse=True)
        
        return related_turns[:3]  # Return top 3 related turns
    
    def get_session_summary(self, session_id: str = None) -> Dict[str, Any]:
        """
        Get a summary of a conversation session.
        
        Args:
            session_id: Session ID (current session if None)
            
        Returns:
            Session summary dictionary
        """
        if session_id:
            session = self.session_cache.get(session_id)
        else:
            session = self.current_session
        
        if not session:
            return {}
        
        # Calculate statistics
        total_turns = len(session.turns)
        avg_confidence = sum(turn.confidence_score for turn in session.turns) / max(total_turns, 1)
        total_sources = sum(turn.sources_count for turn in session.turns)
        
        # Get topic keywords
        all_queries = " ".join(turn.query for turn in session.turns)
        words = all_queries.lower().split()
        word_freq = {}
        for word in words:
            if len(word) > 3:  # Skip short words
                word_freq[word] = word_freq.get(word, 0) + 1
        
        top_topics = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:5]
        
        return {
            'session_id': session.session_id,
            'total_turns': total_turns,
            'duration_minutes': (session.last_activity - session.created_at).total_seconds() / 60,
            'avg_confidence': avg_confidence,
            'total_sources_used': total_sources,
            'top_topics': [topic for topic, count in top_topics],
            'created_at': session.created_at.isoformat(),
            'last_activity': session.last_activity.isoformat()
        }
    
    def list_sessions(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        List recent conversation sessions.
        
        Args:
            limit: Maximum number of sessions to return
            
        Returns:
            List of session summaries
        """
        # Sort sessions by last activity
        sorted_sessions = sorted(
            self.session_cache.values(),
            key=lambda s: s.last_activity,
            reverse=True
        )
        
        return [self.get_session_summary(session.session_id) 
                for session in sorted_sessions[:limit]]
    
    def load_session(self, session_id: str) -> bool:
        """
        Load and set a session as current.
        
        Args:
            session_id: Session ID to load
            
        Returns:
            True if successful, False otherwise
        """
        if session_id in self.session_cache:
            self.current_session = self.session_cache[session_id]
            self.logger.info(f"Loaded session: {session_id}")
            return True
        
        # Try loading from disk
        session_file = self.storage_path / f"{session_id}.json"
        if session_file.exists():
            try:
                session = self._load_session_from_file(session_file)
                self.session_cache[session_id] = session
                self.current_session = session
                self.logger.info(f"Loaded session from disk: {session_id}")
                return True
            except Exception as e:
                self.logger.error(f"Failed to load session {session_id}: {e}")
        
        return False
    
    def clear_old_sessions(self):
        """Clear sessions older than max_session_age."""
        cutoff_time = datetime.now() - self.max_session_age
        
        sessions_to_remove = []
        for session_id, session in self.session_cache.items():
            if session.last_activity < cutoff_time:
                sessions_to_remove.append(session_id)
        
        for session_id in sessions_to_remove:
            del self.session_cache[session_id]
            
            # Remove from disk
            session_file = self.storage_path / f"{session_id}.json"
            if session_file.exists():
                session_file.unlink()
        
        if sessions_to_remove:
            self.logger.info(f"Cleared {len(sessions_to_remove)} old sessions")
    
    def _generate_session_id(self) -> str:
        """Generate a unique session ID."""
        timestamp = datetime.now().isoformat()
        return hashlib.md5(timestamp.encode()).hexdigest()[:12]
    
    def _load_sessions(self):
        """Load existing sessions from disk."""
        try:
            for session_file in self.storage_path.glob("*.json"):
                try:
                    session = self._load_session_from_file(session_file)
                    self.session_cache[session.session_id] = session
                except Exception as e:
                    self.logger.warning(f"Failed to load session {session_file}: {e}")
            
            self.logger.info(f"Loaded {len(self.session_cache)} existing sessions")
            
        except Exception as e:
            self.logger.error(f"Failed to load sessions: {e}")
    
    def _load_session_from_file(self, session_file: Path) -> ConversationSession:
        """Load a session from a JSON file."""
        with open(session_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Convert datetime strings back to datetime objects
        session = ConversationSession(
            session_id=data['session_id'],
            created_at=datetime.fromisoformat(data['created_at']),
            last_activity=datetime.fromisoformat(data['last_activity']),
            metadata=data.get('metadata', {})
        )
        
        # Load turns
        for turn_data in data.get('turns', []):
            turn = ConversationTurn(
                query=turn_data['query'],
                response=turn_data['response'],
                confidence_score=turn_data['confidence_score'],
                sources_count=turn_data['sources_count'],
                reasoning_steps=turn_data['reasoning_steps'],
                timestamp=datetime.fromisoformat(turn_data['timestamp']),
                session_id=turn_data['session_id'],
                turn_id=turn_data['turn_id']
            )
            session.turns.append(turn)
        
        return session
    
    def _save_session(self, session: ConversationSession):
        """Save a session to disk."""
        try:
            session_file = self.storage_path / f"{session.session_id}.json"
            
            # Convert to serializable format
            session_data = {
                'session_id': session.session_id,
                'created_at': session.created_at.isoformat(),
                'last_activity': session.last_activity.isoformat(),
                'metadata': session.metadata,
                'turns': []
            }
            
            for turn in session.turns:
                turn_data = {
                    'query': turn.query,
                    'response': turn.response,
                    'confidence_score': turn.confidence_score,
                    'sources_count': turn.sources_count,
                    'reasoning_steps': turn.reasoning_steps,
                    'timestamp': turn.timestamp.isoformat(),
                    'session_id': turn.session_id,
                    'turn_id': turn.turn_id
                }
                session_data['turns'].append(turn_data)
            
            with open(session_file, 'w', encoding='utf-8') as f:
                json.dump(session_data, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            self.logger.error(f"Failed to save session {session.session_id}: {e}")
    
    def export_session(self, 
                      session_id: str = None, 
                      format: str = "json") -> Optional[str]:
        """
        Export a session to a file.
        
        Args:
            session_id: Session to export (current if None)
            format: Export format ('json' or 'txt')
            
        Returns:
            Path to exported file or None if failed
        """
        session = self.session_cache.get(session_id) if session_id else self.current_session
        
        if not session:
            return None
        
        try:
            if format == "json":
                export_file = self.storage_path / f"export_{session.session_id}.json"
                session_data = self.get_session_summary(session.session_id)
                session_data['full_conversation'] = [
                    {
                        'query': turn.query,
                        'response': turn.response,
                        'confidence': turn.confidence_score,
                        'timestamp': turn.timestamp.isoformat()
                    }
                    for turn in session.turns
                ]
                
                with open(export_file, 'w', encoding='utf-8') as f:
                    json.dump(session_data, f, indent=2, ensure_ascii=False)
                    
            elif format == "txt":
                export_file = self.storage_path / f"export_{session.session_id}.txt"
                
                with open(export_file, 'w', encoding='utf-8') as f:
                    f.write(f"Conversation Session: {session.session_id}\n")
                    f.write(f"Created: {session.created_at}\n")
                    f.write(f"Duration: {len(session.turns)} turns\n")
                    f.write("=" * 50 + "\n\n")
                    
                    for i, turn in enumerate(session.turns, 1):
                        f.write(f"Turn {i} [{turn.timestamp.strftime('%H:%M:%S')}]\n")
                        f.write(f"Q: {turn.query}\n")
                        f.write(f"A: {turn.response}\n")
                        f.write(f"Confidence: {turn.confidence_score:.2f}\n")
                        f.write("-" * 30 + "\n\n")
            
            return str(export_file)
            
        except Exception as e:
            self.logger.error(f"Failed to export session: {e}")
            return None