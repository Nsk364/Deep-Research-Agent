"""
Reasoning step tracking and explanation system.

This module provides detailed tracking of reasoning processes,
decision points, and confidence scoring for transparency.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json


class ReasoningStepType(Enum):
    """Types of reasoning steps."""
    QUERY_ANALYSIS = "query_analysis"
    DECOMPOSITION = "decomposition"
    RETRIEVAL = "retrieval"
    EVALUATION = "evaluation"
    SYNTHESIS = "synthesis"
    VALIDATION = "validation"
    DECISION = "decision"


@dataclass
class ReasoningStep:
    """Represents a single step in the reasoning process."""
    
    step_id: str
    step_type: ReasoningStepType
    description: str
    input_data: Dict[str, Any]
    output_data: Dict[str, Any]
    confidence_score: float
    timestamp: datetime
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'step_id': self.step_id,
            'step_type': self.step_type.value,
            'description': self.description,
            'input_data': self.input_data,
            'output_data': self.output_data,
            'confidence_score': self.confidence_score,
            'timestamp': self.timestamp.isoformat(),
            'duration_ms': self.duration_ms,
            'metadata': self.metadata
        }


@dataclass
class ReasoningTrace:
    """Complete trace of a reasoning process."""
    
    trace_id: str
    query: str
    steps: List[ReasoningStep] = field(default_factory=list)
    overall_confidence: float = 0.0
    total_duration_ms: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)
    
    def add_step(self, step: ReasoningStep):
        """Add a reasoning step to the trace."""
        self.steps.append(step)
        self.total_duration_ms += step.duration_ms
    
    def get_steps_by_type(self, step_type: ReasoningStepType) -> List[ReasoningStep]:
        """Get all steps of a specific type."""
        return [step for step in self.steps if step.step_type == step_type]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'trace_id': self.trace_id,
            'query': self.query,
            'steps': [step.to_dict() for step in self.steps],
            'overall_confidence': self.overall_confidence,
            'total_duration_ms': self.total_duration_ms,
            'created_at': self.created_at.isoformat()
        }


class ReasoningTracker:
    """Tracks and manages reasoning processes."""
    
    def __init__(self, storage_path: str = "./storage/reasoning"):
        """
        Initialize reasoning tracker.
        
        Args:
            storage_path: Path to store reasoning traces
        """
        from pathlib import Path
        
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Current active trace
        self.current_trace: Optional[ReasoningTrace] = None
        
        # Step counter for unique IDs
        self.step_counter = 0
    
    def start_trace(self, query: str, trace_id: str = None) -> str:
        """
        Start a new reasoning trace.
        
        Args:
            query: The query being processed
            trace_id: Optional custom trace ID
            
        Returns:
            Trace ID
        """
        if not trace_id:
            import hashlib
            timestamp = datetime.now().isoformat()
            trace_id = hashlib.md5(f"{query}_{timestamp}".encode()).hexdigest()[:12]
        
        self.current_trace = ReasoningTrace(
            trace_id=trace_id,
            query=query
        )
        
        self.step_counter = 0
        
        self.logger.info(f"Started reasoning trace: {trace_id}")
        return trace_id
    
    def add_step(self, 
                step_type: ReasoningStepType,
                description: str,
                input_data: Dict[str, Any] = None,
                output_data: Dict[str, Any] = None,
                confidence_score: float = 1.0,
                duration_ms: float = 0.0,
                metadata: Dict[str, Any] = None) -> str:
        """
        Add a reasoning step to the current trace.
        
        Args:
            step_type: Type of reasoning step
            description: Human-readable description
            input_data: Input data for this step
            output_data: Output data from this step
            confidence_score: Confidence in this step (0-1)
            duration_ms: Time taken for this step
            metadata: Additional metadata
            
        Returns:
            Step ID
        """
        if not self.current_trace:
            raise ValueError("No active reasoning trace. Call start_trace() first.")
        
        self.step_counter += 1
        step_id = f"{self.current_trace.trace_id}_step_{self.step_counter}"
        
        step = ReasoningStep(
            step_id=step_id,
            step_type=step_type,
            description=description,
            input_data=input_data or {},
            output_data=output_data or {},
            confidence_score=confidence_score,
            timestamp=datetime.now(),
            duration_ms=duration_ms,
            metadata=metadata or {}
        )
        
        self.current_trace.add_step(step)
        
        self.logger.debug(f"Added reasoning step: {step_type.value} - {description}")
        return step_id
    
    def update_step_output(self, 
                          step_id: str, 
                          output_data: Dict[str, Any],
                          confidence_score: float = None):
        """
        Update the output data of a reasoning step.
        
        Args:
            step_id: ID of the step to update
            output_data: New output data
            confidence_score: Updated confidence score
        """
        if not self.current_trace:
            return
        
        for step in self.current_trace.steps:
            if step.step_id == step_id:
                step.output_data.update(output_data)
                if confidence_score is not None:
                    step.confidence_score = confidence_score
                break
    
    def finalize_trace(self, overall_confidence: float = None) -> ReasoningTrace:
        """
        Finalize the current reasoning trace.
        
        Args:
            overall_confidence: Overall confidence score for the trace
            
        Returns:
            Completed reasoning trace
        """
        if not self.current_trace:
            raise ValueError("No active reasoning trace to finalize.")
        
        # Calculate overall confidence if not provided
        if overall_confidence is None:
            if self.current_trace.steps:
                overall_confidence = sum(step.confidence_score for step in self.current_trace.steps) / len(self.current_trace.steps)
            else:
                overall_confidence = 0.0
        
        self.current_trace.overall_confidence = overall_confidence
        
        # Save trace to storage
        self._save_trace(self.current_trace)
        
        completed_trace = self.current_trace
        self.current_trace = None
        
        self.logger.info(f"Finalized reasoning trace: {completed_trace.trace_id}")
        return completed_trace
    
    def get_current_trace(self) -> Optional[ReasoningTrace]:
        """Get the current active trace."""
        return self.current_trace
    
    def load_trace(self, trace_id: str) -> Optional[ReasoningTrace]:
        """
        Load a reasoning trace from storage.
        
        Args:
            trace_id: ID of the trace to load
            
        Returns:
            Loaded reasoning trace or None if not found
        """
        trace_file = self.storage_path / f"{trace_id}.json"
        
        if not trace_file.exists():
            return None
        
        try:
            with open(trace_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Reconstruct trace
            trace = ReasoningTrace(
                trace_id=data['trace_id'],
                query=data['query'],
                overall_confidence=data['overall_confidence'],
                total_duration_ms=data['total_duration_ms'],
                created_at=datetime.fromisoformat(data['created_at'])
            )
            
            # Reconstruct steps
            for step_data in data['steps']:
                step = ReasoningStep(
                    step_id=step_data['step_id'],
                    step_type=ReasoningStepType(step_data['step_type']),
                    description=step_data['description'],
                    input_data=step_data['input_data'],
                    output_data=step_data['output_data'],
                    confidence_score=step_data['confidence_score'],
                    timestamp=datetime.fromisoformat(step_data['timestamp']),
                    duration_ms=step_data['duration_ms'],
                    metadata=step_data['metadata']
                )
                trace.steps.append(step)
            
            return trace
            
        except Exception as e:
            self.logger.error(f"Failed to load trace {trace_id}: {e}")
            return None
    
    def list_traces(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        List recent reasoning traces.
        
        Args:
            limit: Maximum number of traces to return
            
        Returns:
            List of trace summaries
        """
        trace_files = list(self.storage_path.glob("*.json"))
        trace_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        
        traces = []
        for trace_file in trace_files[:limit]:
            try:
                with open(trace_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                summary = {
                    'trace_id': data['trace_id'],
                    'query': data['query'],
                    'overall_confidence': data['overall_confidence'],
                    'total_steps': len(data['steps']),
                    'total_duration_ms': data['total_duration_ms'],
                    'created_at': data['created_at']
                }
                traces.append(summary)
                
            except Exception as e:
                self.logger.warning(f"Failed to read trace file {trace_file}: {e}")
        
        return traces
    
    def analyze_trace(self, trace: ReasoningTrace) -> Dict[str, Any]:
        """
        Analyze a reasoning trace for insights.
        
        Args:
            trace: Reasoning trace to analyze
            
        Returns:
            Analysis results
        """
        analysis = {
            'trace_id': trace.trace_id,
            'query': trace.query,
            'total_steps': len(trace.steps),
            'overall_confidence': trace.overall_confidence,
            'total_duration_ms': trace.total_duration_ms,
            'step_types': {},
            'confidence_distribution': {},
            'bottlenecks': [],
            'decision_points': []
        }
        
        # Analyze step types
        for step in trace.steps:
            step_type = step.step_type.value
            if step_type not in analysis['step_types']:
                analysis['step_types'][step_type] = {
                    'count': 0,
                    'avg_confidence': 0,
                    'total_duration_ms': 0
                }
            
            analysis['step_types'][step_type]['count'] += 1
            analysis['step_types'][step_type]['total_duration_ms'] += step.duration_ms
        
        # Calculate averages
        for step_type_info in analysis['step_types'].values():
            if step_type_info['count'] > 0:
                step_type_info['avg_confidence'] = sum(
                    step.confidence_score for step in trace.steps 
                    if step.step_type.value == step_type_info
                ) / step_type_info['count']
        
        # Analyze confidence distribution
        confidence_ranges = [(0.0, 0.3), (0.3, 0.6), (0.6, 0.8), (0.8, 1.0)]
        for low, high in confidence_ranges:
            range_key = f"{low:.1f}-{high:.1f}"
            count = sum(1 for step in trace.steps if low <= step.confidence_score < high)
            analysis['confidence_distribution'][range_key] = count
        
        # Identify bottlenecks (steps taking >1000ms)
        for step in trace.steps:
            if step.duration_ms > 1000:
                analysis['bottlenecks'].append({
                    'step_id': step.step_id,
                    'description': step.description,
                    'duration_ms': step.duration_ms
                })
        
        # Identify decision points (low confidence steps)
        for step in trace.steps:
            if step.confidence_score < 0.5:
                analysis['decision_points'].append({
                    'step_id': step.step_id,
                    'description': step.description,
                    'confidence_score': step.confidence_score
                })
        
        return analysis
    
    def generate_explanation(self, trace: ReasoningTrace) -> str:
        """
        Generate a human-readable explanation of the reasoning process.
        
        Args:
            trace: Reasoning trace to explain
            
        Returns:
            Human-readable explanation
        """
        explanation_parts = []
        
        explanation_parts.append(f"Reasoning Process for: '{trace.query}'")
        explanation_parts.append("=" * 50)
        
        # Overall summary
        explanation_parts.append(f"Total Steps: {len(trace.steps)}")
        explanation_parts.append(f"Overall Confidence: {trace.overall_confidence:.2f}")
        explanation_parts.append(f"Processing Time: {trace.total_duration_ms:.0f}ms")
        explanation_parts.append("")
        
        # Step-by-step breakdown
        explanation_parts.append("Step-by-Step Process:")
        explanation_parts.append("-" * 25)
        
        for i, step in enumerate(trace.steps, 1):
            confidence_indicator = "🟢" if step.confidence_score > 0.7 else "🟡" if step.confidence_score > 0.4 else "🔴"
            
            explanation_parts.append(f"{i}. {step.step_type.value.replace('_', ' ').title()}")
            explanation_parts.append(f"   {confidence_indicator} {step.description}")
            explanation_parts.append(f"   Confidence: {step.confidence_score:.2f}")
            
            if step.duration_ms > 100:
                explanation_parts.append(f"   Duration: {step.duration_ms:.0f}ms")
            
            # Add key insights from step data
            if step.output_data:
                key_outputs = self._extract_key_outputs(step.output_data)
                if key_outputs:
                    explanation_parts.append(f"   Result: {key_outputs}")
            
            explanation_parts.append("")
        
        # Analysis insights
        analysis = self.analyze_trace(trace)
        
        if analysis['bottlenecks']:
            explanation_parts.append("Performance Notes:")
            for bottleneck in analysis['bottlenecks']:
                explanation_parts.append(f"• Slow step: {bottleneck['description']} ({bottleneck['duration_ms']:.0f}ms)")
            explanation_parts.append("")
        
        if analysis['decision_points']:
            explanation_parts.append("Uncertainty Points:")
            for decision in analysis['decision_points']:
                explanation_parts.append(f"• Low confidence: {decision['description']} ({decision['confidence_score']:.2f})")
            explanation_parts.append("")
        
        return "\n".join(explanation_parts)
    
    def _save_trace(self, trace: ReasoningTrace):
        """Save a reasoning trace to storage."""
        trace_file = self.storage_path / f"{trace.trace_id}.json"
        
        try:
            with open(trace_file, 'w', encoding='utf-8') as f:
                json.dump(trace.to_dict(), f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"Failed to save trace {trace.trace_id}: {e}")
    
    def _extract_key_outputs(self, output_data: Dict[str, Any]) -> str:
        """Extract key information from step output data."""
        key_info = []
        
        if 'results_count' in output_data:
            key_info.append(f"{output_data['results_count']} results")
        
        if 'confidence' in output_data:
            key_info.append(f"confidence {output_data['confidence']:.2f}")
        
        if 'sub_queries' in output_data:
            key_info.append(f"{len(output_data['sub_queries'])} sub-queries")
        
        if 'sources' in output_data:
            key_info.append(f"{len(output_data['sources'])} sources")
        
        return ", ".join(key_info) if key_info else ""
    
    def clear_old_traces(self, days_old: int = 30):
        """
        Clear reasoning traces older than specified days.
        
        Args:
            days_old: Number of days after which to delete traces
        """
        from datetime import timedelta
        
        cutoff_date = datetime.now() - timedelta(days=days_old)
        
        deleted_count = 0
        for trace_file in self.storage_path.glob("*.json"):
            try:
                # Check file modification time
                file_time = datetime.fromtimestamp(trace_file.stat().st_mtime)
                
                if file_time < cutoff_date:
                    trace_file.unlink()
                    deleted_count += 1
                    
            except Exception as e:
                self.logger.warning(f"Failed to process trace file {trace_file}: {e}")
        
        if deleted_count > 0:
            self.logger.info(f"Cleared {deleted_count} old reasoning traces")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get reasoning tracker statistics."""
        trace_files = list(self.storage_path.glob("*.json"))
        
        stats = {
            'total_traces': len(trace_files),
            'storage_path': str(self.storage_path),
            'active_trace': self.current_trace.trace_id if self.current_trace else None
        }
        
        if trace_files:
            # Get recent trace statistics
            recent_traces = self.list_traces(limit=10)
            
            if recent_traces:
                avg_confidence = sum(t['overall_confidence'] for t in recent_traces) / len(recent_traces)
                avg_steps = sum(t['total_steps'] for t in recent_traces) / len(recent_traces)
                avg_duration = sum(t['total_duration_ms'] for t in recent_traces) / len(recent_traces)
                
                stats.update({
                    'avg_confidence': avg_confidence,
                    'avg_steps_per_trace': avg_steps,
                    'avg_duration_ms': avg_duration
                })
        
        return stats