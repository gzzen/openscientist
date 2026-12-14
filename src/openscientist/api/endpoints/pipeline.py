"""Pipeline metadata discovery endpoints (built-in profiles and plugins)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from openscientist.api.auth import get_current_user_from_api_key
from openscientist.database.models import User
from openscientist.plugins import (
    BuiltinPluginDescriptor,
    BuiltinProfileDescriptor,
    get_builtin_plugin_descriptor,
    get_builtin_profile_descriptor,
    list_builtin_plugin_descriptors,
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


class PipelinePluginListResponse(BaseModel):
    """Response for listing built-in lifecycle plugins."""

    plugins: list[BuiltinPluginDescriptor] = Field(
        ..., description="Built-in lifecycle plugins and their API-safe config schemas"
    )
    total: int = Field(..., description="Total number of built-in plugins")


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


@router.get("/plugins", response_model=PipelinePluginListResponse)
async def list_pipeline_plugins(
    _user: User = CURRENT_USER_DEP,
) -> PipelinePluginListResponse:
    """List all built-in lifecycle plugins and their API-safe config JSON Schemas."""
    plugins = list_builtin_plugin_descriptors()
    return PipelinePluginListResponse(plugins=plugins, total=len(plugins))


@router.get("/plugins/{plugin_name}", response_model=BuiltinPluginDescriptor)
async def get_pipeline_plugin(
    plugin_name: str,
    _user: User = CURRENT_USER_DEP,
) -> BuiltinPluginDescriptor:
    """Return metadata and API-safe config JSON Schema for a single built-in plugin."""
    descriptor = get_builtin_plugin_descriptor(plugin_name)
    if descriptor is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown built-in plugin: {plugin_name!r}",
        )
    return descriptor
