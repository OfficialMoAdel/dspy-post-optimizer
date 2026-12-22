"""
Backwards-compatible barrel re-exporting all DSPy signatures and modules from the focused
core submodules (`validators`, `router`, `angles`, `evaluator`, `cascade`, `thread_engine`,
`single_generator`, `steerer`).
"""

from post_optimizer.core.angles import (
    AngleSynthesis,
    AngleTweetDraft,
    PairwiseCompare,
    PairwiseJudgeModule,
    PairwiseTournamentOptimizer,
    ParallelAngleExplorerModule,
)
from post_optimizer.core.cascade import (
    CascadeRepurposerModule,
    MultiPartPlatformRepurpose,
    SinglePlatformRepurpose,
)
from post_optimizer.core.evaluator import (
    ThreadEvaluator,
    ThreadEvaluatorModule,
    TweetEvaluator,
    TweetEvaluatorModule,
    align_category_evaluations,
)
from post_optimizer.core.router import (
    ContentRouter,
    ContentRouterModule,
    normalize_platform_id,
)
from post_optimizer.core.single_generator import (
    TweetGenerator,
    TweetGeneratorModule,
)
from post_optimizer.core.steerer import (
    SurgicalPostSteerer,
    SurgicalPostSteererModule,
    enforce_locked_prefix,
    extract_first_line_hook,
)
from post_optimizer.core.thread_engine import (
    SurgicalTweetRefiner,
    SurgicalTweetRefinerModule,
    ThreadDrafter,
    ThreadDrafterModule,
    ThreadOutline,
    ThreadOutlineModule,
)
from post_optimizer.core.validators import (
    PostValidator,
    copy_lm_preserving_temp,
    make_single_post_reward,
    repair_lm_context,
    run_with_optional_stream,
)

__all__ = [
    "PostValidator",
    "make_single_post_reward",
    "copy_lm_preserving_temp",
    "repair_lm_context",
    "run_with_optional_stream",
    "normalize_platform_id",
    "ContentRouter",
    "ContentRouterModule",
    "SinglePlatformRepurpose",
    "MultiPartPlatformRepurpose",
    "CascadeRepurposerModule",
    "AngleTweetDraft",
    "AngleSynthesis",
    "PairwiseCompare",
    "PairwiseJudgeModule",
    "PairwiseTournamentOptimizer",
    "ParallelAngleExplorerModule",
    "TweetGenerator",
    "TweetGeneratorModule",
    "TweetEvaluator",
    "TweetEvaluatorModule",
    "ThreadEvaluator",
    "ThreadEvaluatorModule",
    "align_category_evaluations",
    "ThreadOutline",
    "ThreadDrafter",
    "SurgicalTweetRefiner",
    "ThreadOutlineModule",
    "ThreadDrafterModule",
    "SurgicalTweetRefinerModule",
    "SurgicalPostSteerer",
    "SurgicalPostSteererModule",
    "extract_first_line_hook",
    "enforce_locked_prefix",
]
