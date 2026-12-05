"""Narrow Win32 process containment primitives.

This module is deliberately free of command parsing.  Callers pass an already
validated argv list and receive a process that is assigned to a non-breakaway
Job Object before its first instruction is resumed.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from ctypes import wintypes
from dataclasses import dataclass


class WindowsNativeUnavailable(RuntimeError):
    pass


def _executable_digest(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


if sys.platform == "win32":
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

    JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
    JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JobObjectExtendedLimitInformation = 9
    CREATE_SUSPENDED = 0x00000004
    CREATE_NO_WINDOW = 0x08000000
    TH32CS_SNAPTHREAD = 0x00000004
    THREAD_SUSPEND_RESUME = 0x0002
    TOKEN_ADJUST_DEFAULT = 0x0080
    TOKEN_QUERY = 0x0008
    TokenIntegrityLevel = 25
    SE_GROUP_INTEGRITY = 0x20

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        )]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class THREADENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD), ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", wintypes.LONG), ("tpDeltaPri", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
        ]

    class SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Sid", wintypes.LPVOID), ("Attributes", wintypes.DWORD)]

    class TOKEN_MANDATORY_LABEL(ctypes.Structure):
        _fields_ = [("Label", SID_AND_ATTRIBUTES)]

    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenThread.restype = wintypes.HANDLE
    kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    kernel32.ResumeThread.restype = wintypes.DWORD
    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.LPVOID)]
    advapi32.ConvertStringSidToSidW.restype = wintypes.BOOL
    advapi32.GetLengthSid.argtypes = [wintypes.LPVOID]
    advapi32.GetLengthSid.restype = wintypes.DWORD
    advapi32.SetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    advapi32.SetTokenInformation.restype = wintypes.BOOL


def _last_error(operation: str) -> WindowsNativeUnavailable:
    return WindowsNativeUnavailable(f"{operation} failed with Win32 error {ctypes.get_last_error()}")


def appcontainer_api_available() -> bool:
    """Return true only when the documented launch entry point is exported."""
    if sys.platform != "win32":
        return False
    for library in ("kernelbase", "advapi32"):
        try:
            dll = ctypes.WinDLL(library, use_last_error=True)
            if getattr(dll, "CreateProcessInSandbox", None) or getattr(dll, "CreateProcessInSandboxW", None):
                return True
        except OSError:
            continue
    return False


@dataclass
class JobOwnedProcess:
    process: subprocess.Popen
    job_handle: int
    low_integrity: bool

    def terminate_tree(self, exit_code: int = 1) -> None:
        if self.process.poll() is None and sys.platform == "win32":
            kernel32.TerminateJobObject(wintypes.HANDLE(self.job_handle), wintypes.UINT(exit_code))
        elif self.process.poll() is None:
            self.process.kill()

    def close_job(self) -> None:
        handle, self.job_handle = self.job_handle, 0
        if handle and sys.platform == "win32":
            kernel32.CloseHandle(wintypes.HANDLE(handle))


def _set_low_integrity(process_handle: int) -> None:
    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(
        wintypes.HANDLE(process_handle), TOKEN_ADJUST_DEFAULT | TOKEN_QUERY, ctypes.byref(token)
    ):
        raise _last_error("OpenProcessToken")
    sid = wintypes.LPVOID()
    try:
        if not advapi32.ConvertStringSidToSidW("S-1-16-4096", ctypes.byref(sid)):
            raise _last_error("ConvertStringSidToSidW")
        label = TOKEN_MANDATORY_LABEL(SID_AND_ATTRIBUTES(sid, SE_GROUP_INTEGRITY))
        sid_len = advapi32.GetLengthSid(sid)
        if not advapi32.SetTokenInformation(
            token, TokenIntegrityLevel, ctypes.byref(label), ctypes.sizeof(label) + sid_len
        ):
            raise _last_error("SetTokenInformation(TokenIntegrityLevel)")
    finally:
        if sid:
            kernel32.LocalFree(sid)
        kernel32.CloseHandle(token)


def _resume_process_threads(pid: int) -> None:
    snapshot = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
    invalid = ctypes.c_void_p(-1).value
    if snapshot == invalid:
        raise _last_error("CreateToolhelp32Snapshot")
    found = False
    entry = THREADENTRY32()
    entry.dwSize = ctypes.sizeof(entry)
    try:
        ok = kernel32.Thread32First(snapshot, ctypes.byref(entry))
        while ok:
            if entry.th32OwnerProcessID == pid:
                thread = kernel32.OpenThread(THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
                if thread:
                    try:
                        if kernel32.ResumeThread(thread) != 0xFFFFFFFF:
                            found = True
                    finally:
                        kernel32.CloseHandle(thread)
            ok = kernel32.Thread32Next(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)
    if not found:
        raise WindowsNativeUnavailable("Could not resume the suspended child process.")


def launch_job_owned(
    argv: list[str], *, cwd: str, env: dict[str, str], stdin: object, stdout: object,
    stderr: object, text: bool, encoding: str | None, errors: str | None,
    bufsize: int, max_processes: int, memory_limit_bytes: int,
    cpu_time_seconds: int, low_integrity: bool,
    expected_executable_sha256: str | None = None,
) -> JobOwnedProcess:
    """Create suspended, assign to a constrained Job, optionally lower IL, resume."""
    if sys.platform != "win32":
        raise WindowsNativeUnavailable("Windows process containment is unavailable on this platform.")
    executable = os.path.realpath(str(argv[0]))
    if not os.path.isabs(executable) or not os.path.isfile(executable):
        raise WindowsNativeUnavailable("Process executable must be an existing absolute path.")
    if expected_executable_sha256 and _executable_digest(executable) != expected_executable_sha256:
        raise WindowsNativeUnavailable("Executable identity changed before process creation.")
    argv = [executable, *[str(item) for item in argv[1:]]]
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        raise _last_error("CreateJobObjectW")
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    flags = (
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_ACTIVE_PROCESS |
        JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY |
        JOB_OBJECT_LIMIT_PROCESS_TIME
    )
    info.BasicLimitInformation.LimitFlags = flags
    info.BasicLimitInformation.ActiveProcessLimit = max_processes
    info.BasicLimitInformation.PerProcessUserTimeLimit = int(cpu_time_seconds * 10_000_000)
    info.ProcessMemoryLimit = memory_limit_bytes
    info.JobMemoryLimit = memory_limit_bytes
    if not kernel32.SetInformationJobObject(
        job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
    ):
        kernel32.CloseHandle(job)
        raise _last_error("SetInformationJobObject")

    proc: subprocess.Popen | None = None
    try:
        proc = subprocess.Popen(
            argv, cwd=cwd, env=env, stdin=stdin, stdout=stdout, stderr=stderr,
            text=text, encoding=encoding, errors=errors, bufsize=bufsize,
            shell=False, creationflags=CREATE_SUSPENDED | CREATE_NO_WINDOW,
            close_fds=True,
        )
        process_handle = int(proc._handle)  # CPython Windows Popen handle.
        if not kernel32.AssignProcessToJobObject(job, wintypes.HANDLE(process_handle)):
            raise _last_error("AssignProcessToJobObject")
        if low_integrity:
            _set_low_integrity(process_handle)
        _resume_process_threads(proc.pid)
        return JobOwnedProcess(proc, int(job), low_integrity)
    except Exception:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        kernel32.CloseHandle(job)
        raise


__all__ = [
    "JobOwnedProcess", "WindowsNativeUnavailable", "appcontainer_api_available",
    "launch_job_owned", "run_trusted_helper",
]


def run_trusted_helper(
    argv: list[str], *, cwd: str | None = None, timeout: float = 30,
    capture_output: bool = True, text: bool = True, input: str | bytes | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess:
    """Run a fixed-schema internal helper in a Job Object.

    This is not exposed to model/user argv and intentionally does not claim
    filesystem isolation. Its purpose is process-tree ownership for trusted
    probes and Git worktree lifecycle helpers.
    """
    if not argv or any("\x00" in str(item) for item in argv):
        raise WindowsNativeUnavailable("Trusted helper argv is invalid.")
    helper_name = os.path.basename(str(argv[0])).lower().removesuffix(".exe")
    if helper_name not in {"git", "powershell", "wmic"}:
        raise WindowsNativeUnavailable(f"Trusted helper schema is not registered: {helper_name}")
    executable = shutil.which(argv[0]) if not os.path.isabs(argv[0]) else argv[0]
    if not executable or not os.path.isfile(executable):
        raise WindowsNativeUnavailable(f"Trusted helper executable not found: {argv[0]}")
    executable = os.path.realpath(executable)
    trusted_roots = [
        os.path.realpath(value) for value in (
            os.environ.get("SYSTEMROOT", ""),
            os.environ.get("ProgramFiles", ""),
            os.environ.get("ProgramW6432", ""),
            os.environ.get("ProgramFiles(x86)", ""),
        ) if value
    ]
    def _is_under_root(root: str) -> bool:
        try:
            return os.path.commonpath(
                [os.path.normcase(executable), os.path.normcase(root)]
            ) == os.path.normcase(root)
        except ValueError:
            return False

    if not any(_is_under_root(root) for root in trusted_roots):
        raise WindowsNativeUnavailable("Trusted helper resolved outside protected install roots.")
    expected_digest = _executable_digest(executable)
    resolved = [executable, *[str(item) for item in argv[1:]]]
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT")
        if key in os.environ
    }
    owned = launch_job_owned(
        resolved,
        cwd=os.path.realpath(cwd or os.getcwd()),
        env=env,
        stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE if capture_output else subprocess.DEVNULL,
        stderr=subprocess.PIPE if capture_output else subprocess.DEVNULL,
        text=text,
        encoding="utf-8" if text else None,
        errors="replace" if text else None,
        bufsize=-1,
        max_processes=16,
        memory_limit_bytes=1024 * 1024 * 1024,
        cpu_time_seconds=max(1, min(int(timeout), 300)),
        low_integrity=False,
        expected_executable_sha256=expected_digest,
    )
    try:
        stdout, stderr = owned.process.communicate(input=input, timeout=timeout)
    except subprocess.TimeoutExpired:
        owned.terminate_tree()
        stdout, stderr = owned.process.communicate()
        owned.close_job()
        raise
    finally:
        if owned.process.poll() is not None:
            owned.close_job()
    result = subprocess.CompletedProcess(resolved, int(owned.process.returncode or 0), stdout, stderr)
    if check and result.returncode:
        raise subprocess.CalledProcessError(result.returncode, result.args, result.stdout, result.stderr)
    return result
