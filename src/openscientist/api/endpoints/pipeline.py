"""Pipeline metadata discovery endpoints (built-in profiles)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from openscientist.api.auth import get_current_user_from_api_key
from openscientist.database.models import User
from openscientist.plugins import (
    BuiltinProfileDescriptor,
    get_builtin_profile_descriptor,
    list_builtin_profile_descriptors,
)

router = APIRouter(prefix="/pipeline", tags=["Pipeline"])

CURRENT_USER_DEP = Depends(get_current_user_from_api_key)


class PipelineProfileListResponse(BaseModel):
    """Response for listing built-in pipeline profiles."""

    profiles: list[BuiltinProfileDescriptor] = Field(
        ..., description="Built-in lifecycle pipeline profiles"
    )
    total: int = Field(..., description="Total number of built-in profiles")


@router.get("/profiles", response_model=PipelineProfileListResponse)
async def list_pipeline_profiles(
    _user: User = CURRENT_USER_DEP,
) -> PipelineProfileListResponse:
    """List all built-in lifecycle pipeline profiles and their API-safe configurations."""
    profiles = list_builtin_profile_descriptors()
    return PipelineProfileListResponse(profiles=profiles, total=len(profiles))


@router.get("/profiles/{profile_name}", response_model=BuiltinProfileDescriptor)
async def get_pipeline_profile(
    profile_name: str,
    _user: User = CURRENT_USER_DEP,
) -> BuiltinProfileDescriptor:
    """Return metadata and API-safe configuration for a single built-in pipeline profile."""
    descriptor = get_builtin_profile_descriptor(profile_name)
    if descriptor is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown pipeline profile: {profile_name!r}",
        )
    return descriptor
