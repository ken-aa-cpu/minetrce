"""Download and configure headless Fabric 1.21.1 server with Fabric API and Carpet Mod."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

ENV_DIR = Path(__file__).resolve().parent
SERVER_DIR = ENV_DIR / "server"
MODS_DIR = SERVER_DIR / "mods"

FABRIC_SERVER_URL = "https://meta.fabricmc.net/v2/versions/loader/1.21.1/0.20.1/1.1.2/server/jar"
FABRIC_API_URL = "https://cdn.modrinth.com/data/P7dR8mSH/versions/5SwzqWUu/fabric-api-0.116.18%2B1.21.1.jar"
CARPET_URL = "https://cdn.modrinth.com/data/TQTTVgYE/versions/f2mvlGrg/fabric-carpet-1.21-1.4.147%2Bv240613.jar"

SERVER_PROPERTIES = """\
# Minecraft server properties for MC AI Headless RL
accepts-transfers=false
allow-flight=true
allow-nether=true
broadcast-console-to-ops=true
broadcast-rcon-to-ops=true
difficulty=normal
enable-command-block=true
enable-jmx-monitoring=false
enable-query=false
enable-rcon=false
enable-status=true
enforce-secure-profile=false
enforce-whitelist=false
entity-broadcast-range-percentage=100
force-gamemode=false
function-permission-level=4
gamemode=survival
generate-structures=true
generator-settings={}
hardcore=false
hide-online-players=false
initial-disabled-packs=
initial-enabled-packs=vanilla
level-name=world
level-seed=
level-type=minecraft\\:normal
max-chained-neighbor-updates=1000000
max-players=20
max-tick-time=-1
max-world-size=29999984
motd=MC AI Headless RL Server
network-compression-threshold=256
online-mode=false
op-permission-level=4
player-idle-timeout=0
prevent-proxy-connections=false
pvp=true
query.port=25565
rate-limit=0
rcon.password=
rcon.port=25575
require-resource-pack=false
resource-pack=
resource-pack-id=
resource-pack-prompt=
resource-pack-sha1=
server-ip=127.0.0.1
server-port=25565
simulation-distance=6
spawn-animals=true
spawn-monsters=true
spawn-npcs=true
spawn-protection=0
sync-chunk-writes=false
use-native-transport=true
view-distance=6
white-list=false
"""


def download_file(url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and not force:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size / (1024*1024):.2f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "mc-ai-setup/1.0"})
    print(f"[DL] {url} -> {dest.name} ...")
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    dest.write_bytes(data)
    print(f"[OK] Saved {dest.name} ({len(data) / (1024*1024):.2f} MB)")


def setup_server(force: bool = False) -> Path:
    SERVER_DIR.mkdir(parents=True, exist_ok=True)
    MODS_DIR.mkdir(parents=True, exist_ok=True)

    download_file(FABRIC_SERVER_URL, SERVER_DIR / "fabric-server-launch.jar", force=force)
    download_file(FABRIC_API_URL, MODS_DIR / "fabric-api-0.116.18+1.21.1.jar", force=force)
    download_file(CARPET_URL, MODS_DIR / "fabric-carpet-1.21-1.4.147+v240613.jar", force=force)

    (SERVER_DIR / "eula.txt").write_text("eula=true\n", encoding="utf-8")
    (SERVER_DIR / "server.properties").write_text(SERVER_PROPERTIES, encoding="utf-8")
    print(f"[OK] Configured eula.txt and server.properties in {SERVER_DIR}")
    return SERVER_DIR


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Setup headless Fabric 1.21.1 server.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    setup_server(force=args.force)
