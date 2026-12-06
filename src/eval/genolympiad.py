"""GenOlympiad evaluator for T2I evaluation."""

from typing import Dict, List

import numpy as np
import torch
from genolympiad_evaluator import GenOlympiadEvaluator as _GenOlympiadJudge


class GenOlympiadEvaluator:
    """Official GenOlympiad harness with a Gemini judge (needs ``GEMINI_API_KEY``).

    Prompts the text encoder would truncate count as not generated (upstream never cuts
    prompts) and get no other score (NaN). Judge answers are cached under ``results_dir``;
    a fixed ``run_name`` keeps re-judging the same images replayable.
    """

    METRICS = _GenOlympiadJudge.METRICS

    def __init__(self, results_dir: str, run_name: str, text_encoder):
        self.text_encoder = text_encoder
        self.judge = _GenOlympiadJudge(results_dir, run_name=run_name)  # eager: a bad key fails before sampling

    def compute_batch_scores(self, images_np: np.ndarray, prompts: List[str]) -> Dict[str, torch.Tensor]:
        enc = self.text_encoder
        too_long = [len(enc.tokenizer(enc.system_prompt + p).input_ids) > enc.max_length for p in prompts]
        scores = self.judge.compute_batch_scores(images_np, prompts, too_long)
        return {k: torch.from_numpy(v) for k, v in scores.items()}
