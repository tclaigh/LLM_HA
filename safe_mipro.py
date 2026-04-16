# -*- coding: utf-8 -*-
"""
Safe MIPRO helpers.

DSPy 的 MIPROv2 在 bootstrap few-shot 全數失敗時，會把 `demo_candidates`
留成 `None`，後續 proposer 直接索引後崩潰。這裡覆寫 bootstrap 階段，
改成逐組容錯，至少保留 zero-shot / labeled few-shot 候選，讓 compile
可以繼續往下執行。
"""

import logging
import random
from typing import Any, Dict, List, Optional

from dspy.teleprompt import MIPROv2
from dspy.teleprompt.bootstrap import BootstrapFewShot, LabeledFewShot
from dspy.teleprompt.mipro_optimizer_v2 import (
    BOOTSTRAPPED_FEWSHOT_EXAMPLES_IN_CONTEXT,
    LABELED_FEWSHOT_EXAMPLES_IN_CONTEXT,
)

logger = logging.getLogger(__name__)


class SafeMIPROv2(MIPROv2):
    """MIPROv2 with per-candidate fallback for few-shot generation."""

    def _bootstrap_fewshot_examples(
        self, program: Any, trainset: List, seed: int, teacher: Any
    ) -> Optional[Dict[int, List]]:
        logger.info("\n==> STEP 1: BOOTSTRAP FEWSHOT EXAMPLES <==")
        if self.max_bootstrapped_demos > 0:
            logger.info(
                "These will be used as few-shot example candidates for our program and for creating instructions.\n"
            )
        else:
            logger.info("These will be used for informing instruction proposal.\n")

        logger.info(f"Bootstrapping N={self.num_candidates} sets of demonstrations...")

        zeroshot = self.max_bootstrapped_demos == 0 and self.max_labeled_demos == 0
        demo_candidates: Dict[int, List] = {
            i: [] for i, _ in enumerate(program.predictors())
        }
        rng = self.rng or random.Random(seed)

        # Mirror DSPy's internal convention: zero-shot, labeled-only, unshuffled
        # bootstrap, then shuffled bootstrap sets.
        num_candidate_sets = self.num_candidates - 3
        successful_sets = 0

        for set_seed in range(-3, num_candidate_sets):
            try:
                program_copy = self._build_demo_candidate_set(
                    base_program=program,
                    trainset=trainset,
                    teacher=teacher,
                    set_seed=set_seed,
                    rng=rng,
                    zeroshot=zeroshot,
                )
            except Exception as exc:
                logger.warning(
                    "Skipping few-shot candidate set %s due to %s: %s",
                    set_seed + 4,
                    type(exc).__name__,
                    exc,
                )
                continue

            for i, _ in enumerate(program.predictors()):
                demo_candidates[i].append(program_copy.predictors()[i].demos)
            successful_sets += 1

        if successful_sets == 0:
            logger.warning(
                "No usable few-shot sets were generated. Falling back to a zero-shot candidate."
            )
            zero_program = program.reset_copy()
            for i, _ in enumerate(program.predictors()):
                demo_candidates[i].append(zero_program.predictors()[i].demos)
        else:
            logger.info(
                "Prepared %s usable few-shot candidate set(s) after fallback handling.",
                successful_sets,
            )

        return demo_candidates

    def _build_demo_candidate_set(
        self,
        *,
        base_program: Any,
        trainset: List,
        teacher: Any,
        set_seed: int,
        rng: random.Random,
        zeroshot: bool,
    ) -> Any:
        trainset_copy = list(trainset)

        print(f"Bootstrapping set {set_seed + 4}/{self.num_candidates}")

        if set_seed == -3:
            return base_program.reset_copy()

        if set_seed == -2:
            if (
                (LABELED_FEWSHOT_EXAMPLES_IN_CONTEXT if zeroshot else self.max_labeled_demos)
                <= 0
            ):
                raise ValueError("labeled few-shot demos are disabled")

            teleprompter = LabeledFewShot(
                k=(
                    LABELED_FEWSHOT_EXAMPLES_IN_CONTEXT
                    if zeroshot
                    else self.max_labeled_demos
                )
            )
            return teleprompter.compile(
                base_program,
                trainset=trainset_copy,
                sample=True,
            )

        if set_seed == -1:
            teleprompter = BootstrapFewShot(
                metric=self.metric,
                max_errors=self.max_errors,
                max_bootstrapped_demos=(
                    BOOTSTRAPPED_FEWSHOT_EXAMPLES_IN_CONTEXT
                    if zeroshot
                    else self.max_bootstrapped_demos
                ),
                max_labeled_demos=(
                    LABELED_FEWSHOT_EXAMPLES_IN_CONTEXT
                    if zeroshot
                    else self.max_labeled_demos
                ),
                teacher_settings=self.teacher_settings,
                max_rounds=1,
            )
            return teleprompter.compile(
                base_program,
                teacher=teacher,
                trainset=trainset_copy,
            )

        rng.shuffle(trainset_copy)
        max_bootstrapped = (
            BOOTSTRAPPED_FEWSHOT_EXAMPLES_IN_CONTEXT
            if zeroshot
            else self.max_bootstrapped_demos
        )
        if max_bootstrapped <= 0:
            raise ValueError("bootstrapped few-shot demos are disabled")

        teleprompter = BootstrapFewShot(
            metric=self.metric,
            max_errors=self.max_errors,
            metric_threshold=self.metric_threshold,
            max_bootstrapped_demos=rng.randint(1, max_bootstrapped),
            max_labeled_demos=(
                LABELED_FEWSHOT_EXAMPLES_IN_CONTEXT
                if zeroshot
                else self.max_labeled_demos
            ),
            teacher_settings=self.teacher_settings,
            max_rounds=1,
        )
        return teleprompter.compile(
            base_program,
            teacher=teacher,
            trainset=trainset_copy,
        )
