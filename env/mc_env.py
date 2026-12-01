"""Python Gym-like wrapper for the headless Fabric 1.21.1 + Carpet + mc_ai_bridge server."""

from __future__ import annotations

import json
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from mc_ai.spec.observation_action_spec import ActionPacket, ObservationPacket, pack_observation_dict

ENV_DIR = Path(__file__).resolve().parent
DEFAULT_SERVER_DIR = ENV_DIR / "server"
DEFAULT_VOCAB_PATH = ENV_DIR.parent / "data" / "processed" / "vocab_1_21_1.json"


class HeadlessMCEnv:
    """Manages a headless Fabric 1.21.1 server and communicates over localhost TCP JSON lines."""

    def __init__(
        self,
        server_dir: Path | str = DEFAULT_SERVER_DIR,
        vocab_path: Path | str = DEFAULT_VOCAB_PATH,
        port: int = 25599,
        bot_name: str = "ai_bot",
        start_server: bool = True,
        java_mem: str = "2G",
        startup_timeout_s: float = 120.0,
    ) -> None:
        self.server_dir = Path(server_dir).resolve()
        self.vocab_path = Path(vocab_path).resolve()
        self.port = int(port)
        self.bot_name = bot_name
        self.start_server = start_server
        self.java_mem = java_mem
        self.startup_timeout_s = startup_timeout_s

        self._proc: Optional[subprocess.Popen[str]] = None
        self._sock: Optional[socket.socket] = None
        self._rfile = None
        self._log_file = None

        if self.start_server:
            self._launch_server()
        self._connect(timeout_s=self.startup_timeout_s)

    def _launch_server(self) -> None:
        jar_path = self.server_dir / "fabric-server-launch.jar"
        if not jar_path.is_file():
            raise FileNotFoundError(f"Missing server jar: {jar_path}")

        log_path = self.server_dir / "mc_ai_headless.log"
        self._log_file = log_path.open("w", encoding="utf-8")
        cmd = [
            "java",
            f"-Xmx{self.java_mem}",
            f"-Xms1G",
            f"-Dmcai.vocab={self.vocab_path}",
            f"-Dmcai.port={self.port}",
            "-jar",
            str(jar_path),
            "--nogui",
        ]
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.server_dir),
            stdin=subprocess.PIPE,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )

    def _connect(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        last_err: Optional[Exception] = None
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                log_tail = ""
                log_path = self.server_dir / "mc_ai_headless.log"
                if log_path.is_file():
                    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    log_tail = "\n".join(lines[-30:])
                raise RuntimeError(
                    f"Headless MC server exited early with code {self._proc.returncode}.\n{log_tail}"
                )
            try:
                sock = socket.create_connection(("127.0.0.1", self.port), timeout=5.0)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(30.0)
                self._sock = sock
                self._rfile = sock.makefile("r", encoding="utf-8")
                ping_resp = self._rpc({"cmd": "ping"})
                if ping_resp.get("ok"):
                    return
            except Exception as exc:
                last_err = exc
                self._close_socket()
                time.sleep(0.5)
        raise TimeoutError(f"Timed out waiting for mc_ai_bridge on port {self.port}: {last_err}")

    def _close_socket(self) -> None:
        if self._rfile is not None:
            try:
                self._rfile.close()
            except Exception:
                pass
            self._rfile = None
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def _rpc(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self._sock is None or self._rfile is None:
            raise RuntimeError("Socket is not connected")
        msg = json.dumps(payload) + "\n"
        self._sock.sendall(msg.encode("utf-8"))
        line = self._rfile.readline()
        if not line:
            raise ConnectionError("Bridge closed TCP connection unexpectedly")
        resp = json.loads(line)
        if not resp.get("ok", False):
            raise RuntimeError(f"Bridge RPC failed: {resp.get('error', resp)}")
        return resp

    @staticmethod
    def _extract_info(resp: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "tick": int(resp.get("tick", 0)),
            "pos": tuple(float(v) for v in resp.get("pos", (0.0, 0.0, 0.0))),
            "yaw": float(resp.get("yaw", 0.0)),
            "pitch": float(resp.get("pitch", 0.0)),
            "alive": bool(resp.get("alive", True)),
        }

    def ping(self) -> int:
        return int(self._rpc({"cmd": "ping"})["tick"])

    def send_command(self, command: str) -> int:
        resp = self._rpc({"cmd": "command", "command": command.lstrip("/")})
        return int(resp.get("result", 0))

    def set_tick_rate(self, tps: int) -> None:
        """Set Minecraft 1.21.1 native /tick rate (e.g. 200 or 1000 for RL speed-up)."""
        self.send_command(f"tick rate {int(tps)}")

    def spawn(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
    ) -> Tuple[ObservationPacket, Dict[str, Any]]:
        payload: Dict[str, Any] = {"cmd": "spawn", "name": self.bot_name}
        if x is not None:
            payload["x"] = float(x)
        if y is not None:
            payload["y"] = float(y)
        if z is not None:
            payload["z"] = float(z)
        resp = self._rpc(payload)
        return pack_observation_dict(resp), self._extract_info(resp)

    def reset(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
        clear_inventory: bool = True,
    ) -> Tuple[ObservationPacket, Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "cmd": "reset",
            "name": self.bot_name,
            "clear_inventory": bool(clear_inventory),
        }
        if x is not None:
            payload["x"] = float(x)
        if y is not None:
            payload["y"] = float(y)
        if z is not None:
            payload["z"] = float(z)
        resp = self._rpc(payload)
        return pack_observation_dict(resp), self._extract_info(resp)

    def observe(self) -> Tuple[ObservationPacket, Dict[str, Any]]:
        resp = self._rpc({"cmd": "observe", "name": self.bot_name})
        return pack_observation_dict(resp), self._extract_info(resp)

    def step(self, action: ActionPacket) -> Tuple[ObservationPacket, Dict[str, Any]]:
        resp = self._rpc(
            {
                "cmd": "step",
                "name": self.bot_name,
                "action": action.to_dict(),
            }
        )
        return pack_observation_dict(resp), self._extract_info(resp)

    def close(self) -> Optional[int]:
        exit_code: Optional[int] = None
        if self._sock is not None:
            try:
                self.send_command("stop")
            except Exception:
                pass
            self._close_socket()
        if self._proc is not None:
            if self._proc.stdin is not None and self._proc.poll() is None:
                try:
                    self._proc.stdin.write("stop\n")
                    self._proc.stdin.flush()
                except Exception:
                    pass
            try:
                exit_code = self._proc.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                exit_code = self._proc.wait(timeout=10.0)
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
            self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        return exit_code

    def __enter__(self) -> "HeadlessMCEnv":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
