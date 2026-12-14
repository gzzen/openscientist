"""
API endpoint modules.
"""

from .job_feedback import router as job_feedback_router
from .job_knowledge import router as job_knowledge_router
from .job_pipeline import router as job_pipeline_router
from .jobs import router as jobs_router
from .keys import router as keys_router
from .pipeline import router as pipeline_router
from .shares import router as shares_router
from .skills import router as skills_router

__all__ = [
    "job_feedback_router",
    "job_knowledge_router",
    "job_pipeline_router",
    "jobs_router",
    "keys_router",
    "pipeline_router",
    "shares_router",
    "skills_router",
]
