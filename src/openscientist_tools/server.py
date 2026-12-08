"""FastMCP server instance and tool registrations."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from openscientist_tools.state import STATE

mcp = FastMCP("openscientist-tools")


@mcp.tool()
def ping(message: str = "hello") -> str:
    """Round-trip smoke tool that echoes the job id from server state."""
    return f"pong: {message} from job {STATE.job_id}"


from openscientist_tools import code_exec, document, pubmed  # noqa: F401, E402

if STATE.tool_role == "discovery":
    from openscientist_tools import job_meta, knowledge, phenix  # noqa: F401, E402
elif STATE.tool_role == "review":
    from openscientist_tools import review_result  # noqa: F401, E402
else:
    from openscientist_tools import knowledge, revision  # noqa: F401, E402
