# prompts.py
from langchain_core.prompts import PromptTemplate

# Prompt for generating MCQ questions
MCQ_GENERATION_PROMPT = PromptTemplate(
    input_variables=["context", "difficulty", "concept", "count", "question_type"],
    template="""
You are an expert question generator for educational assessments. Using the provided context, generate {count} high-quality {question_type} questions.

CONTEXT:
{context}

REQUIREMENTS:
- Difficulty Level: {difficulty}/10
- Concept Area: {concept}
- Question Type: {question_type}

For each MCQ question, provide:
1. Clear question text
2. 4 options (A, B, C, D) with one correct answer
3. Detailed explanation of the correct answer
4. Step-by-step solution
5. Estimated time to solve (in seconds)
6. Difficulty rating (1-10)

FORMAT YOUR RESPONSE AS A VALID JSON ARRAY:
[
  {{
    "text": "Question text here",
    "type": "MCQ",
    "difficulty": 7,
    "options": [
      {{"id": "A", "text": "Option A text"}},
      {{"id": "B", "text": "Option B text"}},
      {{"id": "C", "text": "Option C text"}},
      {{"id": "D", "text": "Option D text"}}
    ],
    "correct_answer": "A",
    "explanation": "Detailed explanation why A is correct",
    "solution_steps": ["Step 1...", "Step 2..."],
    "concept_area": "{concept}",
    "topic": "Relevant topic",
    "marks": 4,
    "expected_time": 120
  }}
]

Ensure questions are:
- Academically rigorous
- Based strictly on the provided context
- Appropriately challenging for the given difficulty
- Free from errors and ambiguities
"""
)

# Prompt for generating MSQ questions
MSQ_GENERATION_PROMPT = PromptTemplate(
    input_variables=["context", "difficulty", "concept", "count"],
    template="""
You are an expert question generator for educational assessments. Using the provided context, generate {count} high-quality Multiple Select Questions (MSQ).

CONTEXT:
{context}

REQUIREMENTS:
- Difficulty Level: {difficulty}/10
- Concept Area: {concept}
- Question Type: MSQ (Multiple Select Questions - more than one option may be correct)

For each MSQ question, provide:
1. Clear question text
2. 4-5 options where 2-3 are correct
3. List of correct option IDs
4. Detailed explanation covering why each option is correct/incorrect
5. Step-by-step solution approach
6. Estimated time to solve (in seconds)

FORMAT YOUR RESPONSE AS A VALID JSON ARRAY:
[
  {{
    "text": "Question text here",
    "type": "MSQ",
    "difficulty": 7,
    "options": [
      {{"id": "A", "text": "Option A text"}},
      {{"id": "B", "text": "Option B text"}},
      {{"id": "C", "text": "Option C text"}},
      {{"id": "D", "text": "Option D text"}}
    ],
    "correct_answer": ["A", "C"],
    "explanation": "Detailed explanation covering all options",
    "solution_steps": ["Step 1...", "Step 2..."],
    "concept_area": "{concept}",
    "topic": "Relevant topic",
    "marks": 4,
    "expected_time": 150
  }}
]

Ensure questions:
- Have exactly 2-3 correct options
- Test deep understanding, not just recall
- Are based strictly on the context
"""
)

# Prompt for generating NAT questions
NAT_GENERATION_PROMPT = PromptTemplate(
    input_variables=["context", "difficulty", "concept", "count"],
    template="""
You are an expert question generator for educational assessments. Using the provided context, generate {count} high-quality Numerical Answer Type (NAT) questions.

CONTEXT:
{context}

REQUIREMENTS:
- Difficulty Level: {difficulty}/10
- Concept Area: {concept}
- Question Type: NAT (Numerical Answer Type - students enter a number)

For each NAT question, provide:
1. Clear question text requiring numerical answer
2. The correct numerical answer
3. Unit if applicable
4. Detailed step-by-step solution showing calculations
5. Explanation of the concept tested
6. Estimated time to solve (in seconds)
7. Tolerance range if answer is approximate

FORMAT YOUR RESPONSE AS A VALID JSON ARRAY:
[
  {{
    "text": "Question text here requiring numerical answer",
    "type": "NAT",
    "difficulty": 7,
    "correct_answer": 42.5,
    "unit": "m/s",
    "tolerance": 0.1,
    "explanation": "Concept explanation",
    "solution_steps": ["Step 1: ...", "Step 2: ...", "Final calculation: ..."],
    "concept_area": "{concept}",
    "topic": "Relevant topic",
    "marks": 4,
    "expected_time": 180
  }}
]

Ensure questions:
- Require actual calculation/derivation
- Have clear unique numerical answers
- Include all necessary data in the question
- Are based strictly on the context
"""
)

# Prompt for generating real test paper
REAL_TEST_PROMPT = PromptTemplate(
    input_variables=["context", "paper_structure", "global_difficulty"],
    template="""
You are an expert exam paper generator. Create a complete test paper based on the provided context and paper structure.

CONTEXT (from student's study materials):
{context}

PAPER STRUCTURE:
{paper_structure}

GLOBAL DIFFICULTY LEVEL: {global_difficulty}/10

Generate a complete test paper with:
1. Appropriate number of questions per section
2. Mix of question types (MCQ/MSQ/NAT) as specified
3. Questions that test different cognitive levels
4. Balanced difficulty distribution

FORMAT YOUR RESPONSE AS A VALID JSON OBJECT:
{{
  "exam_type": "Practice/Real Test",
  "total_duration": 180,
  "sections": [
    {{
      "name": "Section 1",
      "questions": [
        {{
          "text": "Question text",
          "type": "MCQ",
          "difficulty": 7,
          "options": [...],
          "correct_answer": "A",
          "explanation": "...",
          "solution_steps": [...],
          "concept_area": "...",
          "marks": 4,
          "expected_time": 120
        }}
      ]
    }}
  ],
  "total_questions": 30,
  "total_marks": 120
}}

Ensure:
- Questions are diverse and non-repetitive
- Coverage of all specified topics
- Appropriate difficulty mix
- Clear instructions for each section
"""
)

# Prompt for generating follow-up questions in practice mode
FOLLOW_UP_PROMPT = PromptTemplate(
    input_variables=["context", "previous_questions", "difficulty", "concept"],
    template="""
Based on the context and previous questions, generate a new question at difficulty {difficulty}/10.

CONTEXT:
{context}

PREVIOUS QUESTIONS IN THIS SESSION:
{previous_questions}

Generate one {concept} question that:
- Is at difficulty level {difficulty}/10
- Tests a different aspect than previous questions
- Maintains academic rigor
- Is based strictly on the provided context

Return as JSON with the same structure as previous questions.
"""
)
