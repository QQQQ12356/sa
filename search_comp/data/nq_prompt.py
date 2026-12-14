"""Historical imports for NQ collections."""
from .qa_prompt import (QA_EFFICIENT_V2 as NQ_EFFICIENT_V2,
                        QA_EFFICIENT_V3 as NQ_EFFICIENT_V3, NQ_TASK_PROMPTS,
                        RETRIEVAL_GUIDANCE, teacher_task_prompt)

__all__ = ['NQ_EFFICIENT_V2', 'NQ_EFFICIENT_V3', 'NQ_TASK_PROMPTS',
           'RETRIEVAL_GUIDANCE', 'teacher_task_prompt']
