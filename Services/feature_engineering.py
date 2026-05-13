# services/feature_engineering.py
import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Tuple
import json

logger = logging.getLogger(__name__)

class FeatureEngineeringService:
    """Service for calculating features from raw CSV data"""

    def __init__(self, student_id):
        self.student_id = student_id
        self.behavior_data = None
        self.response_data = None
        self.session_data = None

    def load_csv_data(self, behavior_path, responses_path, sessions_path):
        """Load CSV data for a student"""
        try:
            self.behavior_data = pd.read_csv(behavior_path)
            self.response_data = pd.read_csv(responses_path)
            self.session_data = pd.read_csv(sessions_path)

            # Convert timestamp columns
            for df in [self.behavior_data, self.response_data, self.session_data]:
                if 'timestamp' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['timestamp'])

            logger.info(f"Loaded data for student {self.student_id}: "
                       f"{len(self.behavior_data)} behavior logs, "
                       f"{len(self.response_data)} responses, "
                       f"{len(self.session_data)} sessions")

            return True
        except Exception as e:
            logger.error(f"Error loading CSV data: {str(e)}")
            return False

    def calculate_practice_features(self) -> pd.DataFrame:
        """
        Calculate all 12 practice mode features from raw data
        Returns DataFrame with features per question attempt
        """
        if self.response_data is None or self.response_data.empty:
            logger.warning("No response data available")
            return pd.DataFrame()

        features_list = []

        # Sort responses by timestamp
        responses = self.response_data.sort_values('timestamp')

        for idx, row in responses.iterrows():
            # Get previous responses for rolling calculations
            prev_responses = responses.iloc[:idx]

            feature_row = {}

            # 1. Accuracy
            feature_row['accuracy'] = 1 if row.get('correct', False) else 0

            # 2. Normalized Response Time
            time_spent = row.get('time_spent', 0) / 1000  # Convert to seconds
            expected_time = row.get('expected_time', 60)
            feature_row['normalized_response_time'] = min(time_spent / expected_time, 3.0)

            # 3. Rolling Time Variance (last 5 questions)
            if len(prev_responses) >= 5:
                recent_times = prev_responses.tail(5)['time_spent'].values / 1000
                feature_row['rolling_time_variance'] = np.var(recent_times)
            else:
                feature_row['rolling_time_variance'] = 0

            # 4. Answer Change Count
            feature_row['answer_change_count'] = row.get('answer_changes', 0)

            # 5. Stress Score (from behavior data)
            feature_row['stress_score'] = self._calculate_stress_score(
                row.get('question_id'), row.get('timestamp')
            )

            # 6. Confidence Index
            feature_row['confidence_index'] = self._calculate_confidence_index(
                row, prev_responses
            )

            # 7. Concept Mastery Score
            feature_row['concept_mastery_score'] = self._calculate_concept_mastery(
                row.get('concept_area'), prev_responses
            )

            # 8. Current Question Difficulty
            feature_row['current_question_difficulty'] = row.get('difficulty', 5) / 10

            # 9. Consecutive Correct Streak
            feature_row['consecutive_correct_streak'] = self._calculate_streak(
                prev_responses, correct_only=True
            )

            # 10. Fatigue Indicator
            feature_row['fatigue_indicator'] = self._calculate_fatigue(
                prev_responses, row
            )

            # 11. Focus Loss Frequency
            feature_row['focus_loss_frequency'] = self._calculate_focus_loss(
                row.get('question_id'), row.get('timestamp')
            )

            # 12. Preferred Difficulty Offset (from user profile)
            feature_row['preferred_difficulty_offset'] = row.get('difficulty_preference', 0)

            # Target: Next question difficulty (from next response if exists)
            if idx < len(responses) - 1:
                next_response = responses.iloc[idx + 1]
                feature_row['next_difficulty'] = next_response.get('difficulty', 5) / 10
            else:
                feature_row['next_difficulty'] = None

            features_list.append(feature_row)

        df = pd.DataFrame(features_list)

        # Remove rows with missing target
        df = df.dropna(subset=['next_difficulty'])

        logger.info(f"Calculated {len(df)} practice feature rows")
        return df

    def calculate_global_features(self) -> pd.DataFrame:
        """
        Calculate all 12 global mode features from session data
        Returns DataFrame with features per session
        """
        if self.session_data is None or self.session_data.empty:
            logger.warning("No session data available")
            return pd.DataFrame()

        features_list = []
        sessions = self.session_data.sort_values('timestamp')

        for idx, session in sessions.iterrows():
            # Get previous sessions for trend calculations
            prev_sessions = sessions.iloc[:idx]

            feature_row = {}

            # Get questions in this session
            session_questions = self.response_data[
                self.response_data['session_id'] == session.get('session_id')
            ]

            if len(session_questions) == 0:
                continue

            # 1. Session Accuracy Average
            feature_row['session_accuracy_avg'] = session_questions['correct'].mean()

            # 2. Average Solved Difficulty
            solved = session_questions[session_questions['correct'] == True]
            if len(solved) > 0:
                feature_row['avg_solved_difficulty'] = solved['difficulty'].mean() / 10
            else:
                feature_row['avg_solved_difficulty'] = 0

            # 3. Maximum Difficulty Sustained
            feature_row['max_difficulty_sustained'] = self._calculate_max_sustained_difficulty(
                session_questions
            )

            # 4. Performance Trend Slope
            feature_row['performance_trend_slope'] = self._calculate_performance_trend(
                prev_sessions, session
            )

            # 5. Retention Score
            feature_row['retention_score'] = self._calculate_retention_score(
                prev_sessions, session_questions
            )

            # 6. Burnout Risk Index
            feature_row['burnout_risk_index'] = self._calculate_burnout_risk(
                prev_sessions, session, session_questions
            )

            # 7. Stress Trend Slope
            feature_row['stress_trend_slope'] = self._calculate_stress_trend(
                prev_sessions, session
            )

            # 8. Concept Coverage Ratio
            feature_row['concept_coverage_ratio'] = self._calculate_concept_coverage(
                prev_sessions, session_questions
            )

            # 9. High Difficulty Accuracy
            feature_row['high_difficulty_accuracy'] = self._calculate_high_difficulty_accuracy(
                session_questions
            )

            # 10. Consistency Index
            feature_row['consistency_index'] = self._calculate_consistency_index(
                prev_sessions, session
            )

            # 11. Average Response Time Trend
            feature_row['avg_response_time_trend'] = self._calculate_time_trend(
                prev_sessions, session_questions
            )

            # 12. Serious Test Performance Score
            feature_row['serious_test_performance_score'] = self._calculate_serious_test_score(
                prev_sessions
            )

            # Target: Global readiness score (from next session if exists)
            if idx < len(sessions) - 1:
                next_session = sessions.iloc[idx + 1]
                next_session_questions = self.response_data[
                    self.response_data['session_id'] == next_session.get('session_id')
                ]
                feature_row['readiness_difficulty_score'] = self._calculate_readiness_score(
                    next_session_questions
                )
            else:
                feature_row['readiness_difficulty_score'] = None

            features_list.append(feature_row)

        df = pd.DataFrame(features_list)
        df = df.dropna(subset=['readiness_difficulty_score'])

        logger.info(f"Calculated {len(df)} global feature rows")
        return df

    def _calculate_stress_score(self, question_id, timestamp) -> float:
        """Calculate stress score from behavior data during question"""
        if self.behavior_data is None:
            return 0.5

        # Get behavior logs around this question time
        time_window = pd.Timedelta(minutes=2)
        start_time = timestamp - time_window
        end_time = timestamp + time_window

        question_behavior = self.behavior_data[
            (self.behavior_data['timestamp'] >= start_time) &
            (self.behavior_data['timestamp'] <= end_time)
        ]

        if len(question_behavior) == 0:
            return 0.5

        stress_indicators = []

        # Mouse speed variance
        mouse_events = question_behavior[question_behavior['type'] == 'mouse_move']
        if len(mouse_events) > 5:
            speeds = []
            for i in range(1, len(mouse_events)):
                prev = mouse_events.iloc[i-1]
                curr = mouse_events.iloc[i]
                time_diff = (curr['timestamp'] - prev['timestamp']).total_seconds()
                if time_diff > 0:
                    # Calculate speed if we had coordinates
                    speeds.append(100 / time_diff)  # Mock speed
            if speeds:
                stress_indicators.append(min(np.var(speeds) / 1000, 1))

        # Tab switches
        tab_switches = len(question_behavior[question_behavior['type'] == 'visibility_change'])
        stress_indicators.append(min(tab_switches / 3, 1))

        # Click frequency
        clicks = len(question_behavior[question_behavior['type'] == 'click'])
        stress_indicators.append(min(clicks / 10, 1))

        return np.mean(stress_indicators) if stress_indicators else 0.5

    def _calculate_confidence_index(self, current_response, prev_responses) -> float:
        """Calculate confidence index based on behavior and history"""
        factors = []

        # Factor: Answer changes (fewer changes = higher confidence)
        answer_changes = current_response.get('answer_changes', 0)
        factors.append(max(0, 1 - (answer_changes / 3)))

        # Factor: Response time relative to average
        if len(prev_responses) > 0:
            avg_time = prev_responses['time_spent'].mean()
            current_time = current_response.get('time_spent', avg_time)
            time_ratio = current_time / avg_time if avg_time > 0 else 1

            if 0.7 <= time_ratio <= 1.3:
                factors.append(0.8)
            elif 0.5 <= time_ratio <= 1.5:
                factors.append(0.5)
            else:
                factors.append(0.2)

        # Factor: Previous accuracy in same concept
        concept = current_response.get('concept_area')
        if concept and len(prev_responses) > 0:
            same_concept = prev_responses[prev_responses['concept_area'] == concept]
            if len(same_concept) > 0:
                concept_accuracy = same_concept['correct'].mean()
                factors.append(concept_accuracy)

        return np.mean(factors) if factors else 0.5

    def _calculate_concept_mastery(self, concept, prev_responses) -> float:
        """Calculate mastery score for a concept"""
        if not concept or len(prev_responses) == 0:
            return 0.5

        concept_responses = prev_responses[prev_responses['concept_area'] == concept]
        if len(concept_responses) == 0:
            return 0.5

        # Weighted by recency
        weights = np.linspace(0.5, 1.0, len(concept_responses))
        return np.average(concept_responses['correct'].astype(float), weights=weights)

    def _calculate_streak(self, prev_responses, correct_only=True) -> float:
        """Calculate current streak normalized to 0-1"""
        if len(prev_responses) == 0:
            return 0

        streak = 0
        for _, row in prev_responses.iloc[::-1].iterrows():
            if correct_only and row['correct']:
                streak += 1
            elif not correct_only and not row['correct']:
                streak += 1
            else:
                break

        return min(streak / 10, 1.0)

    def _calculate_fatigue(self, prev_responses, current_response) -> float:
        """Calculate fatigue indicator"""
        if len(prev_responses) < 5:
            return 0.3

        # Check response time trend
        recent_times = prev_responses.tail(5)['time_spent'].values / 1000
        time_trend = recent_times[-1] / np.mean(recent_times) if len(recent_times) > 0 else 1

        # Check accuracy trend
        recent_accuracy = prev_responses.tail(5)['correct'].mean()
        overall_accuracy = prev_responses['correct'].mean()

        fatigue = 0
        if time_trend > 1.2:
            fatigue += 0.4
        if recent_accuracy < overall_accuracy * 0.8:
            fatigue += 0.4
        if len(prev_responses) > 20:
            fatigue += 0.2

        return min(fatigue, 1.0)

    def _calculate_focus_loss(self, question_id, timestamp) -> float:
        """Calculate focus loss frequency during question"""
        if self.behavior_data is None:
            return 0

        time_window = pd.Timedelta(minutes=2)
        start_time = timestamp - time_window
        end_time = timestamp + time_window

        question_behavior = self.behavior_data[
            (self.behavior_data['timestamp'] >= start_time) &
            (self.behavior_data['timestamp'] <= end_time)
        ]

        tab_switches = len(question_behavior[question_behavior['type'] == 'visibility_change'])
        inactivity_periods = len(question_behavior[question_behavior['type'] == 'inactivity'])

        focus_loss = (tab_switches * 0.3 + inactivity_periods * 0.7) / 3
        return min(focus_loss, 1.0)

    def _calculate_max_sustained_difficulty(self, session_questions) -> float:
        """Calculate maximum difficulty sustained with >70% accuracy"""
        if len(session_questions) < 3:
            return 0

        difficulties = {}
        for difficulty in range(1, 11):
            diff_questions = session_questions[session_questions['difficulty'] == difficulty]
            if len(diff_questions) >= 3:
                accuracy = diff_questions['correct'].mean()
                if accuracy >= 0.7:
                    difficulties[difficulty] = accuracy

        if difficulties:
            return max(difficulties.keys()) / 10
        return 0

    def _calculate_performance_trend(self, prev_sessions, current_session) -> float:
        """Calculate performance trend slope"""
        if len(prev_sessions) < 3:
            return 0

        # Get session accuracies
        accuracies = []
        for _, session in prev_sessions.tail(5).iterrows():
            session_qs = self.response_data[
                self.response_data['session_id'] == session['session_id']
            ]
            if len(session_qs) > 0:
                accuracies.append(session_qs['correct'].mean())

        if len(accuracies) < 2:
            return 0

        x = np.arange(len(accuracies))
        slope, _, _, _, _ = stats.linregress(x, accuracies)
        return float(np.tanh(slope))  # Normalize to -1 to 1

    def _calculate_retention_score(self, prev_sessions, current_questions) -> float:
        """Calculate retention score based on repeated concepts"""
        if len(prev_sessions) < 2:
            return 0.5

        # Find concepts seen before
        concepts_seen = set()
        for _, session in prev_sessions.tail(3).iterrows():
            session_qs = self.response_data[
                self.response_data['session_id'] == session['session_id']
            ]
            concepts_seen.update(session_qs['concept_area'].unique())

        # Check current performance on those concepts
        retention_scores = []
        for concept in concepts_seen:
            concept_qs = current_questions[current_questions['concept_area'] == concept]
            if len(concept_qs) > 0:
                retention_scores.append(concept_qs['correct'].mean())

        if retention_scores:
            return np.mean(retention_scores)
        return 0.5

    def _calculate_burnout_risk(self, prev_sessions, current_session, current_questions) -> float:
        """Calculate burnout risk index"""
        risk_factors = []

        # Session length factor
        session_duration = current_session.get('duration', 0) / 3600  # hours
        if session_duration > 2:
            risk_factors.append(0.8)
        elif session_duration > 1:
            risk_factors.append(0.5)
        else:
            risk_factors.append(0.2)

        # Session frequency factor
        if len(prev_sessions) >= 3:
            last_week = pd.Timestamp.now() - pd.Timedelta(days=7)
            recent_sessions = prev_sessions[prev_sessions['timestamp'] > last_week]
            if len(recent_sessions) > 5:
                risk_factors.append(0.7)

        # Performance drop factor
        if len(prev_sessions) >= 2:
            prev_session = prev_sessions.iloc[-1]
            prev_qs = self.response_data[
                self.response_data['session_id'] == prev_session['session_id']
            ]
            if len(prev_qs) > 0 and len(current_questions) > 0:
                prev_acc = prev_qs['correct'].mean()
                curr_acc = current_questions['correct'].mean()
                if curr_acc < prev_acc * 0.7:
                    risk_factors.append(0.6)

        return np.mean(risk_factors) if risk_factors else 0.3

    def _calculate_stress_trend(self, prev_sessions, current_session) -> float:
        """Calculate stress trend across sessions"""
        if len(prev_sessions) < 3:
            return 0

        stress_levels = []
        for _, session in prev_sessions.tail(5).iterrows():
            session_qs = self.response_data[
                self.response_data['session_id'] == session['session_id']
            ]
            if len(session_qs) > 0:
                # Average stress from questions in session
                session_stress = session_qs.apply(
                    lambda row: self._calculate_stress_score(row['question_id'], row['timestamp']),
                    axis=1
                ).mean()
                stress_levels.append(session_stress)

        if len(stress_levels) >= 2:
            x = np.arange(len(stress_levels))
            slope, _, _, _, _ = stats.linregress(x, stress_levels)
            return float(np.tanh(slope))
        return 0

    def _calculate_concept_coverage(self, prev_sessions, current_questions) -> float:
        """Calculate concept coverage ratio"""
        all_concepts = set()
        mastered_concepts = set()

        # Get all concepts from all sessions
        for _, session in prev_sessions.iterrows():
            session_qs = self.response_data[
                self.response_data['session_id'] == session['session_id']
            ]
            all_concepts.update(session_qs['concept_area'].unique())

        all_concepts.update(current_questions['concept_area'].unique())

        # Check mastery (accuracy > 0.8 on at least 3 questions)
        for concept in all_concepts:
            concept_qs = self.response_data[
                self.response_data['concept_area'] == concept
            ]
            if len(concept_qs) >= 3 and concept_qs.tail(3)['correct'].mean() >= 0.8:
                mastered_concepts.add(concept)

        if all_concepts:
            return len(mastered_concepts) / len(all_concepts)
        return 0

    def _calculate_high_difficulty_accuracy(self, session_questions) -> float:
        """Calculate accuracy on high difficulty questions (top 25%)"""
        if len(session_questions) < 4:
            return 0

        difficulty_threshold = session_questions['difficulty'].quantile(0.75)
        high_diff = session_questions[session_questions['difficulty'] >= difficulty_threshold]

        if len(high_diff) > 0:
            return high_diff['correct'].mean()
        return 0

    def _calculate_consistency_index(self, prev_sessions, current_session) -> float:
        """Calculate consistency index (inverse of variance)"""
        if len(prev_sessions) < 3:
            return 1.0

        accuracies = []
        for _, session in prev_sessions.tail(10).iterrows():
            session_qs = self.response_data[
                self.response_data['session_id'] == session['session_id']
            ]
            if len(session_qs) > 0:
                accuracies.append(session_qs['correct'].mean())

        if len(accuracies) > 1 and np.var(accuracies) > 0:
            return 1.0 / (1.0 + np.var(accuracies))
        return 1.0

    def _calculate_time_trend(self, prev_sessions, current_questions) -> float:
        """Calculate average response time trend"""
        if len(prev_sessions) < 3:
            return 0

        avg_times = []
        for _, session in prev_sessions.tail(5).iterrows():
            session_qs = self.response_data[
                self.response_data['session_id'] == session['session_id']
            ]
            if len(session_qs) > 0:
                avg_times.append(session_qs['time_spent'].mean())

        if len(avg_times) >= 2:
            x = np.arange(len(avg_times))
            slope, _, _, _, _ = stats.linregress(x, avg_times)
            return float(np.tanh(slope / 1000))  # Normalize
        return 0

    def _calculate_serious_test_score(self, prev_sessions) -> float:
        """Calculate performance in serious (real) tests"""
        serious_tests = prev_sessions[prev_sessions['test_type'] == 'real']
        if len(serious_tests) == 0:
            return 0

        scores = []
        for _, session in serious_tests.tail(3).iterrows():
            session_qs = self.response_data[
                self.response_data['session_id'] == session['session_id']
            ]
            if len(session_qs) > 0:
                scores.append(session_qs['correct'].mean())

        return np.mean(scores) if scores else 0

    def _calculate_readiness_score(self, session_questions) -> float:
        """Calculate readiness difficulty score for a session"""
        if len(session_questions) == 0:
            return 0.5

        # Weighted combination of accuracy and difficulty
        avg_difficulty = session_questions['difficulty'].mean() / 10
        accuracy = session_questions['correct'].mean()

        # Readiness score = accuracy * difficulty (normalized)
        return float(accuracy * avg_difficulty)
    