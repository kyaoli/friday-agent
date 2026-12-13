"""Host permission checks and inline confirmation for model tool calls."""

from collections.abc import Awaitable, Callable
import inspect
import json
from pathlib import PurePosixPath
import re
import shlex
from typing import Literal, get_args

from .access import ShellGrant
from .sandbox import PermissionMode as PermissionMode, normalize_mode

ApprovalPolicy = Literal["ask", "never"]
ApprovalHandler = Callable[[str, str | dict, str], bool | Awaitable[bool]]
_COMMAND_START = r"(?:^|[\n;|&(])[ \t]*(?:(?:exec|command|builtin)\s+)?(?:[^\s;|&()]+/)?"
_DANGEROUS = re.compile(
    _COMMAND_START + r"(?:"
    r"(?:sudo|doas|su|shred|mkfs(?:\.[\w-]+)?|wipefs|mount|umount|"
    r"reboot|shutdown|poweroff|pkill|killall)(?=$|[\s;|&)])"
    r"|kill[ \t]+(?!-0(?:\s|$))[^\n;|&]+"
    r"|dd\s+[^\n;|&]*\bof=[\"']?/dev/"
    r"|chmod\s+[^\n;|&]*(?:-R|--recursive)\s+[^\n;|&]*\s/(?:\s|$)"
    r"|git\s+(?:reset\s+--hard|clean\s+-\w*f\w*|push\s+(?:--force(?:-with-lease)?|-f))(?=$|[\s;|&)])"
    r")",
)
_REMOVE = re.compile(_COMMAND_START + r"rm[ \t]+([^\n;|&)]+)")
_REMOTE_SCRIPT = re.compile(_COMMAND_START + r"(?:curl|wget)\b[^\n|]*\|\s*"
                            r"(?:[^\s;|&()]+/)?(?:bash|sh|zsh|python[\d.]*)\b")
_RECURSIVE_PIPE = re.compile(r"(?P<fn>:|[A-Za-z_]\w*)\s*\(\s*\)\s*\{\s*(?P=fn)\s*\|\s*(?P=fn)\s*&")
_EXTERNAL_WRITE_REASON = "This command requests a write outside the workspace."
_EXTERNAL_REDIRECT = re.compile(
    r"""(?:>>?|<>)[ \t]*(?!(?:/dev/null|'/dev/null'|"/dev/null")(?=$|[\s;|&()<>]))"""
    r"""['"]?(?:/|\.\.(?:/|$))"""
)
_CREDENTIAL_FILE = (
    r"(?:\.env(?:\.(?!(?:example|sample|template)\b)[\w.-]+)?|id_(?:rsa|dsa|ecdsa|ed25519)|"
    r"\.netrc|\.npmrc|\.pypirc|\.git-credentials|\.aws/credentials|\.docker/config\.json|"
    r"\.kube/config|\.config/gcloud/application_default_credentials\.json|"
    r"proc/(?:self|thread-self|\d+)/environ)"
)
_CREDENTIAL_PATH = re.compile(r"(?:^|/)" + _CREDENTIAL_FILE + r"$")
_CREDENTIAL_READ = re.compile(
    _COMMAND_START + r"(?:cat|head|tail|less|more|grep|rg|awk|sed|base64|source|curl|scp|rsync|\.)"
    r"[ \t]+[^\n;&|]*?(?:[/\s'\"<@]|(?<=[ \t]))" + _CREDENTIAL_FILE + r"(?=$|[\s'\"<>;|&)])"
)
_SECRET_NAME = (
    r"[A-Z0-9_]*(?:API_KEY|ACCESS_KEY(?:_ID)?|PRIVATE_KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?)"
    r"(?![A-Z0-9_])"
)
_SECRET_VARIABLE = re.compile(r"\$\{?" + _SECRET_NAME)
_ENV_DISCLOSURE = re.compile(
    _COMMAND_START + r"(?:(?:printenv|env|set)(?:[ \t]+(?:-0|--null))?[ \t]*(?=$|[\n;|&)>])"
    r"|printenv[ \t]+[^\n;&|]*?\b" + _SECRET_NAME + r"|export[ \t]+-p(?=$|[\s;|&)])" + r")"
)
_CREDENTIAL_REASON = "This action may disclose credentials or sensitive environment data."


def is_credential_path(path: str) -> bool:
    return bool(_CREDENTIAL_PATH.search(path))


def _destructive_removal(command: str) -> bool:
    for match in _REMOVE.finditer(command):
        try:
            arguments = shlex.split(match[1], comments=True)
        except ValueError:
            continue
        recursive = force = broad = False
        options = True
        for arg in arguments:
            if options and arg == "--":
                options = False
            elif options and arg.startswith("--"):
                recursive |= arg == "--recursive"
                force |= arg == "--force"
                broad |= arg == "--no-preserve-root"
            elif options and arg.startswith("-"):
                recursive |= "r" in arg or "R" in arg
                force |= "f" in arg
            else:
                broad |= arg in {".", "..", "/"} or arg.startswith(("../", "/")) or "*" in arg
        if recursive and (force or broad):
            return True
    return False


def is_dangerous_command(command: str) -> str | None:
    """Recognize explicit approval triggers in a shell command."""
    if _CREDENTIAL_READ.search(command) or _SECRET_VARIABLE.search(command) or _ENV_DISCLOSURE.search(command):
        return _CREDENTIAL_REASON
    if _destructive_removal(command):
        return "This command requests a potentially destructive recursive removal."
    if _RECURSIVE_PIPE.search(command):
        return "This shell function recursively spawns background processes."
    if _DANGEROUS.search(command):
        return "This command contains a potentially destructive or privileged operation."
    if _REMOTE_SCRIPT.search(command):
        return "This command pipes a remote download into an interpreter."
    if _EXTERNAL_REDIRECT.search(command):
        return _EXTERNAL_WRITE_REASON
    return None


def _object(arguments):
    try:
        value = json.loads(arguments) if isinstance(arguments, str) else arguments
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


class Policy:
    def __init__(self, mode: PermissionMode = "workspace-write", approval: ApprovalPolicy = "ask",
                 handler: ApprovalHandler | None = None, *, access=None):
        self.mode = normalize_mode(mode)
        if approval not in get_args(ApprovalPolicy):
            raise ValueError("Expected ask or never for approvals.")
        self.approval = approval
        self.handler = handler
        self.access = access

    async def authorize(self, name: str, arguments: str | dict, risk: str) -> tuple[bool, str | ShellGrant]:
        if risk == "blocked":
            return False, "Tool is outside this session's permissions."
        # Tool allowlists still apply. Mode entry, not each call, is the consent boundary.
        if self.mode == "full-access":
            return True, ""
        if (self.mode == "read-only" and risk not in {"read_only", "delegation"}
                and not (name == "run_shell" and risk == "approval")):
            return False, "This session is read-only."

        reason = None
        if name == "run_shell":
            if risk == "external_write":
                return False, "This session requires a confined shell."
            args = _object(arguments)
            if args.get("write_paths") and (self.mode != "workspace-write" or not self.access):
                return False, "Write grants require a workspace-write session with host approval."
            command = args.get("command")
            if isinstance(command, str):
                reason = is_dangerous_command(command)
                # The one-shot prompt already shows the full command and resolved destinations.
                if args.get("write_paths") and reason == _EXTERNAL_WRITE_REASON:
                    reason = None
        elif name == "read_file":
            path = _object(arguments).get("path")
            if isinstance(path, str) and is_credential_path(path):
                reason = _CREDENTIAL_REASON
        elif name == "write_file":
            path = _object(arguments).get("path")
            if isinstance(path, str):
                target = PurePosixPath(path)
                if target.is_absolute() or ".." in target.parts:
                    return False, "File paths must stay in the workspace."
        elif risk in {"approval", "external_write"}:
            reason = "This tool can change state outside the workspace."

        if reason is not None:
            approved, reason = await self.confirm(name, arguments, reason)
            if not approved:
                return False, reason
        if self.access and name in ("read_file", "list_dir", "run_shell"):
            return await self.access.authorize(name, _object(arguments), self.confirm)
        return True, ""

    async def confirm(self, name, arguments, reason):
        if self.approval == "never" or self.handler is None:
            return False, reason + " Human confirmation is unavailable."
        approved = self.handler(name, arguments, reason)
        if inspect.isawaitable(approved):
            approved = await approved
        return approved is True, reason
