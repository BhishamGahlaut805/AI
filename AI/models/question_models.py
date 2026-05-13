# models/question_models.py
from typing import List, Optional, Dict, Any
from pydantic import BaseModel
from enum import Enum

class QuestionType(str, Enum):
    MCQ = "MCQ"
    MSQ = "MSQ"
    NAT = "NAT"

class DifficultyLevel(str, Enum):
    VERY_EASY = "very_easy"
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    VERY_HARD = "very_hard"

class Question(BaseModel):
    id: str
    text: str
    type: QuestionType
    difficulty: float  # 0-1 scale
    difficulty_level: DifficultyLevel
    options: Optional[List[Dict[str, str]]] = None
    correct_answer: Any
    explanation: str
    solution_steps: Optional[List[str]] = None
    concept_area: str
    topic: str
    subtopic: Optional[str] = None
    marks: int
    expected_time: int
    metadata: Optional[Dict[str, Any]] = None

    def dict(self, *args, **kwargs):
        """Convert to dictionary for JSON serialization"""
        d = super().dict(*args, **kwargs)
        # Convert enum to string
        d['type'] = self.type.value
        d['difficulty_level'] = self.difficulty_level.value
        return d

class QuestionBatch(BaseModel):
    batch_id: str
    questions: List[Question]
    batch_type: str
    difficulty_range: Dict[str, float]
    total_questions: int
    batch_number: int
    remaining_questions: int

class PaperStructure(BaseModel):
    exam_type: str
    total_duration: int
    sections: List[Dict[str, Any]]
    topics: List[str]
    difficulty_preferences: Optional[Dict[str, float]] = None