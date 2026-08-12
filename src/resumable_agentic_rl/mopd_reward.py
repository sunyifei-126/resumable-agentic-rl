"""Dense clipped token reward for Multi-Teacher On-Policy Distillation."""

from __future__ import annotations

import math


def mopd_token_reward(
    teacher_probability: float,
    student_probability: float,
    clip_value: float,
) -> float:
    if not 0.0 < teacher_probability <= 1.0:
        raise ValueError("teacher_probability must be in (0, 1]")
    if not 0.0 < student_probability <= 1.0:
        raise ValueError("student_probability must be in (0, 1]")
    if clip_value <= 0:
        raise ValueError("clip_value must be positive")
    ratio = math.log(teacher_probability / student_probability)
    return max(-clip_value, min(clip_value, ratio))


def mopd_sequence_reward(
    teacher_probabilities: list[float],
    student_probabilities: list[float],
    clip_value: float,
) -> list[float]:
    if len(teacher_probabilities) != len(student_probabilities):
        raise ValueError("teacher and student sequences must have equal length")
    return [
        mopd_token_reward(teacher, student, clip_value)
        for teacher, student in zip(teacher_probabilities, student_probabilities)
    ]
