"""Pro video analysis and editing for JARVIS, powered by FFmpeg.

Capabilities
------------
* Full analysis: duration/resolution/fps, scene-cut detection
  (frame-by-frame scene scoring), silence segments, loudness.
* Auto edit: removes long silences, concatenates the kept segments,
  cleans background noise (afftdn + high-pass), boosts/normalises
  dialogue (dynaudnorm + loudnorm), applies VFX/colour presets, and
  exports horizontal or vertical (9:16) video.
* Frame extraction for frame-by-frame inspection.
* Resource sourcing: search GitHub repositories and download release
  assets / direct files into a local resources folder. Downloads are
  size-capped, optionally SHA-256 verified, and never executed
  automatically.

The original file is never modified; edits are written to a new file.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

_RESOURCE_DIR = Path.home() / "4LE-JARVIS" / "resources"
_MAX_DOWNLOAD_BYTES = 500 * 1024 * 1024
_ALLOWED_DOWNLOAD_HOSTS = {
    "github.com",
    "objects.githubusercontent.com",
    "raw.githubusercontent.com",
    "release-assets.githubusercontent.com",
}

_VFX_PRESETS = {
    "none": "",
    "cinematic": "eq=contrast=1.08:saturation=1.12:brightness=0.01,vignette=PI/5",
    "punch": "eq=contrast=1.15:saturation=1.25,unsharp=5:5:0.8:3:3:0.4",
    "clean": "hqdn3d=1.5:1.5:6:6,eq=contrast=1.04:saturation=1.05,unsharp=3:3:0.5",
    "warm": "colorbalance=rs=0.08:gs=0.02:bs=-0.08,eq=saturation=1.1",
    "mono": "hue=s=0,eq=contrast=1.1",
}

_AUDIO_CHAIN = (
    "highpass=f=80,"
    "afftdn=nf=-25,"
    "dynaudnorm=f=150:g=15:p=0.9,"
    "loudnorm=I=-16:TP=-1.5:LRA=11"
)


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path:
        return path
    # Bundled fallback: imageio-ffmpeg ships a static ffmpeg binary inside
    # the app, so video editing works with nothing installed on the PC.
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    raise RuntimeError(
        "FFmpeg is not available. Install FFmpeg, then retry."
    )


def _ffprobe() -> str | None:
    return shutil.which("ffprobe")


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=3600)


def _probe_via_ffmpeg(path: str) -> dict:
    """Metadata from `ffmpeg -i` when ffprobe is not installed."""
    result = _run([_ffmpeg(), "-hide_banner", "-i", str(path)])
    text = result.stderr or ""
    duration = 0.0
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    if m:
        duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    width = height = None
    fps = 0.0
    video_codec = audio_codec = None
    for line in text.splitlines():
        if "Video:" in line:
            vm = re.search(r"Video: (\w+)", line)
            video_codec = vm.group(1) if vm else None
            dm = re.search(r"(\d{2,5})x(\d{2,5})", line)
            if dm:
                width, height = int(dm.group(1)), int(dm.group(2))
            fm = re.search(r"([\d.]+) fps", line)
            fps = float(fm.group(1)) if fm else 0.0
        if "Audio:" in line:
            am = re.search(r"Audio: (\w+)", line)
            audio_codec = am.group(1) if am else None
    if not duration and not width:
        raise RuntimeError(f"Could not read video info: {text[-300:]}")
    return {
        "duration_s": round(duration, 3),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "video_codec": video_codec,
        "audio_codec": audio_codec,
        "has_audio": bool(audio_codec),
    }


def probe(path: str) -> dict:
    ffprobe = _ffprobe()
    if not ffprobe:
        return _probe_via_ffmpeg(path)
    result = _run(
        [
            ffprobe, "-v", "quiet", "-print_format", "json",
            "-show_format", "-show_streams", str(path),
        ]
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr[-400:]}")
    data = json.loads(result.stdout or "{}")
    fmt = data.get("format", {})
    video = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "video"),
        {},
    )
    audio = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "audio"),
        {},
    )
    fps = 0.0
    rate = str(video.get("avg_frame_rate") or "0/1")
    if "/" in rate:
        num, den = rate.split("/", 1)
        fps = float(num) / float(den) if float(den) else 0.0
    return {
        "duration_s": round(float(fmt.get("duration") or 0), 3),
        "width": video.get("width"),
        "height": video.get("height"),
        "fps": round(fps, 3),
        "video_codec": video.get("codec_name"),
        "audio_codec": audio.get("codec_name"),
        "has_audio": bool(audio),
    }


def detect_scene_cuts(path: str, threshold: float = 0.35) -> list[float]:
    """Frame-by-frame scene scoring; returns cut timestamps in seconds."""
    threshold = max(0.05, min(0.95, float(threshold)))
    result = _run(
        [
            _ffmpeg(), "-hide_banner", "-i", str(path),
            "-filter:v", f"select='gt(scene,{threshold})',metadata=print",
            "-an", "-f", "null", "-",
        ]
    )
    cuts = [
        round(float(m), 3)
        for m in re.findall(r"pts_time:([0-9.]+)", result.stderr or "")
    ]
    return sorted(set(cuts))


def detect_silences(
    path: str, noise_db: float = -35.0, min_duration: float = 0.6
) -> list[dict]:
    result = _run(
        [
            _ffmpeg(), "-hide_banner", "-i", str(path),
            "-af", f"silencedetect=noise={noise_db}dB:d={min_duration}",
            "-vn", "-f", "null", "-",
        ]
    )
    starts = [float(m) for m in re.findall(r"silence_start: ([0-9.]+)", result.stderr or "")]
    ends = [float(m) for m in re.findall(r"silence_end: ([0-9.]+)", result.stderr or "")]
    silences = []
    for i, start in enumerate(starts):
        end = ends[i] if i < len(ends) else None
        silences.append({"start": round(start, 3), "end": round(end, 3) if end else None})
    return silences


def keep_segments(duration: float, silences: list[dict], pad: float = 0.15):
    """Invert silence segments into speech/action segments to keep."""
    segments = []
    cursor = 0.0
    for silence in silences:
        start = max(0.0, silence["start"] - pad)
        if start > cursor + 0.2:
            segments.append((round(cursor, 3), round(start, 3)))
        end = silence["end"]
        cursor = duration if end is None else min(duration, end + pad)
    if cursor < duration - 0.2:
        segments.append((round(cursor, 3), round(duration, 3)))
    return segments or [(0.0, round(duration, 3))]


def analyze_video(path: str, scene_threshold: float = 0.35) -> dict:
    info = probe(path)
    cuts = detect_scene_cuts(path, scene_threshold)
    silences = detect_silences(path) if info["has_audio"] else []
    return {
        **info,
        "scene_cuts_s": cuts,
        "scene_count": len(cuts) + 1,
        "silences": silences,
        "keep_segments": keep_segments(info["duration_s"], silences),
    }


def _aspect_filter(aspect: str) -> str:
    aspect = str(aspect or "original").lower()
    if aspect == "vertical":
        return "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
    if aspect == "horizontal":
        return "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080"
    if aspect == "square":
        return "scale=1080:1080:force_original_aspect_ratio=increase,crop=1080:1080"
    return "scale=trunc(iw/2)*2:trunc(ih/2)*2"


def auto_edit(
    path: str,
    output: str = "",
    aspect: str = "original",
    vfx: str = "clean",
    remove_silence: bool = True,
    clean_audio: bool = True,
) -> dict:
    info = probe(path)
    duration = info["duration_s"]
    if remove_silence and info["has_audio"]:
        segments = keep_segments(duration, detect_silences(path))
    else:
        segments = [(0.0, duration)]
    if not output:
        src = Path(path)
        output = str(src.with_name(src.stem + "_4le_edit.mp4"))

    vfx_filter = _VFX_PRESETS.get(str(vfx).lower(), _VFX_PRESETS["clean"])
    video_chain = ",".join(
        part for part in (_aspect_filter(aspect), vfx_filter, "fps=30") if part
    )

    filters = []
    concat_inputs = []
    for i, (start, end) in enumerate(segments):
        filters.append(
            f"[0:v]trim=start={start}:end={end},setpts=PTS-STARTPTS,"
            f"{video_chain}[v{i}]"
        )
        if info["has_audio"]:
            filters.append(
                f"[0:a]atrim=start={start}:end={end},asetpts=PTS-STARTPTS[a{i}]"
            )
            concat_inputs.append(f"[v{i}][a{i}]")
        else:
            concat_inputs.append(f"[v{i}]")
    if info["has_audio"]:
        filters.append(
            "".join(concat_inputs)
            + f"concat=n={len(segments)}:v=1:a=1[vcat][acat]"
        )
        audio_out = "[acat]"
        if clean_audio:
            filters.append(f"[acat]{_AUDIO_CHAIN}[aout]")
            audio_out = "[aout]"
        maps = ["-map", "[vcat]", "-map", audio_out]
    else:
        filters.append(
            "".join(concat_inputs) + f"concat=n={len(segments)}:v=1:a=0[vcat]"
        )
        maps = ["-map", "[vcat]"]

    cmd = [
        _ffmpeg(), "-hide_banner", "-y", "-i", str(path),
        "-filter_complex", ";".join(filters),
        *maps,
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p",
    ]
    if info["has_audio"]:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd += ["-movflags", "+faststart", str(output)]
    result = _run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg edit failed: {result.stderr[-800:]}")
    return {
        "output": output,
        "segments_kept": segments,
        "scene_cuts_s": detect_scene_cuts(path),
        "aspect": aspect,
        "vfx": vfx,
        "audio_cleaned": bool(clean_audio and info["has_audio"]),
        "output_info": probe(output),
    }


def extract_frames(path: str, output_dir: str = "", fps: float = 1.0) -> dict:
    src = Path(path)
    out_dir = Path(output_dir) if output_dir else src.with_name(src.stem + "_frames")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = _run(
        [
            _ffmpeg(), "-hide_banner", "-y", "-i", str(path),
            "-vf", f"fps={max(0.1, min(60.0, float(fps)))}",
            str(out_dir / "frame_%06d.jpg"),
        ]
    )
    if result.returncode != 0:
        raise RuntimeError(f"Frame extraction failed: {result.stderr[-500:]}")
    frames = sorted(str(p) for p in out_dir.glob("frame_*.jpg"))
    return {"output_dir": str(out_dir), "frame_count": len(frames), "frames": frames[:20]}


def resources_search(query: str, limit: int = 8) -> dict:
    """Search GitHub repositories for editing tools/resources."""
    q = urllib.parse.quote(str(query))
    url = (
        "https://api.github.com/search/repositories"
        f"?q={q}&sort=stars&order=desc&per_page={max(1, min(20, int(limit)))}"
    )
    request = urllib.request.Request(
        url, headers={"Accept": "application/vnd.github+json", "User-Agent": "4LE-JARVIS"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.loads(response.read().decode("utf-8"))
    return {
        "query": query,
        "results": [
            {
                "name": item.get("full_name"),
                "stars": item.get("stargazers_count"),
                "description": item.get("description"),
                "url": item.get("html_url"),
                "license": (item.get("license") or {}).get("spdx_id"),
            }
            for item in data.get("items", [])
        ],
    }


def resources_download(url: str, filename: str = "", sha256: str = "") -> dict:
    """Download a resource from GitHub into the local resources folder.

    Downloaded files are stored only — never executed automatically.
    """
    parsed = urllib.parse.urlparse(str(url))
    if parsed.scheme != "https" or parsed.hostname not in _ALLOWED_DOWNLOAD_HOSTS:
        raise RuntimeError(
            "Only HTTPS downloads from GitHub hosts are allowed "
            f"({', '.join(sorted(_ALLOWED_DOWNLOAD_HOSTS))})."
        )
    name = Path(filename or Path(parsed.path).name).name
    if not name:
        raise RuntimeError("Could not determine a filename for the download.")
    _RESOURCE_DIR.mkdir(parents=True, exist_ok=True)
    target = _RESOURCE_DIR / name
    request = urllib.request.Request(
        url, headers={"User-Agent": "4LE-JARVIS"}
    )
    digest = hashlib.sha256()
    total = 0
    with urllib.request.urlopen(request, timeout=60) as response, open(
        target, "wb"
    ) as handle:
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_DOWNLOAD_BYTES:
                handle.close()
                target.unlink(missing_ok=True)
                raise RuntimeError("Download exceeds the 500 MB safety cap.")
            digest.update(chunk)
            handle.write(chunk)
    actual = digest.hexdigest()
    if sha256 and actual.lower() != str(sha256).lower():
        target.unlink(missing_ok=True)
        raise RuntimeError("SHA-256 mismatch; downloaded file deleted.")
    return {"path": str(target), "bytes": total, "sha256": actual}



def _encode_args(has_audio: bool) -> list[str]:
    args = ["-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p"]
    if has_audio:
        args += ["-c:a", "aac", "-b:a", "192k"]
    return args + ["-movflags", "+faststart"]


def trim_clip(path: str, start: float, end: float, output: str = "") -> dict:
    """Element edit: cut one exact segment out of a clip."""
    info = probe(path)
    start = max(0.0, float(start))
    end = min(info["duration_s"], float(end))
    if end <= start:
        raise RuntimeError("Trim end must be after start.")
    if not output:
        src = Path(path)
        output = str(src.with_name(f"{src.stem}_trim_{start:g}_{end:g}.mp4"))
    cmd = [_ffmpeg(), "-hide_banner", "-y", "-i", str(path),
           "-vf", f"trim=start={start}:end={end},setpts=PTS-STARTPTS"]
    if info["has_audio"]:
        cmd += ["-af", f"atrim=start={start}:end={end},asetpts=PTS-STARTPTS"]
    cmd += _encode_args(info["has_audio"]) + [str(output)]
    result = _run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Trim failed: {result.stderr[-500:]}")
    return {"output": output, "start": start, "end": end,
            "output_info": probe(output)}


def join_clips(paths: list[str], output: str = "") -> dict:
    """Element edit: join clips in order, normalising size/fps/audio."""
    paths = [str(p) for p in (paths or []) if str(p).strip()]
    if len(paths) < 2:
        raise RuntimeError("Join needs at least two clips.")
    if not output:
        first = Path(paths[0])
        output = str(first.with_name(first.stem + "_joined.mp4"))
    inputs, filters, concat = [], [], []
    for i, clip in enumerate(paths):
        inputs += ["-i", clip]
        filters.append(
            f"[{i}:v]scale=1920:1080:force_original_aspect_ratio=decrease,"
            f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=30,setsar=1[v{i}]"
        )
        clip_info = probe(clip)
        filters.append(
            f"[{i}:a]aresample=44100[a{i}]"
            if clip_info["has_audio"]
            else "anullsrc=r=44100:cl=stereo,"
            f"atrim=0:{clip_info['duration_s']}[a{i}]"
        )
        concat.append(f"[v{i}][a{i}]")
    filters.append("".join(concat) + f"concat=n={len(paths)}:v=1:a=1[v][a]")
    cmd = [_ffmpeg(), "-hide_banner", "-y", *inputs,
           "-filter_complex", ";".join(filters),
           "-map", "[v]", "-map", "[a]"] + _encode_args(True) + [str(output)]
    result = _run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Join failed: {result.stderr[-500:]}")
    return {"output": output, "clips": paths, "output_info": probe(output)}


def add_caption(path: str, text: str, output: str = "") -> dict:
    """Element edit: burn a caption/title onto the video."""
    info = probe(path)
    if not output:
        src = Path(path)
        output = str(src.with_name(src.stem + "_caption.mp4"))
    safe = str(text).replace(chr(92), chr(92)*2).replace(":", chr(92)+":").replace(chr(39), chr(92)+chr(39))
    draw = (
        f"drawtext=text='{safe}':fontcolor=white:fontsize=h/18:"
        "box=1:boxcolor=black@0.55:boxborderw=12:"
        "x=(w-text_w)/2:y=h-text_h-h/12"
    )
    cmd = [_ffmpeg(), "-hide_banner", "-y", "-i", str(path), "-vf", draw]
    if info["has_audio"]:
        cmd += ["-c:a", "copy"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    result = _run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Caption failed: {result.stderr[-500:]}")
    return {"output": output, "caption": text, "output_info": probe(output)}


def set_speed(path: str, speed: float, output: str = "") -> dict:
    """Element edit: speed ramp a clip (0.25x slow-mo to 4x timelapse)."""
    info = probe(path)
    speed = max(0.25, min(4.0, float(speed)))
    if not output:
        src = Path(path)
        output = str(src.with_name(f"{src.stem}_{speed:g}x.mp4"))
    cmd = [_ffmpeg(), "-hide_banner", "-y", "-i", str(path),
           "-vf", f"setpts=PTS/{speed}"]
    if info["has_audio"]:
        cmd += ["-af", f"atempo={speed}"]
    cmd += _encode_args(info["has_audio"]) + [str(output)]
    result = _run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Speed change failed: {result.stderr[-500:]}")
    return {"output": output, "speed": speed, "output_info": probe(output)}


def video_editor(parameters: dict, player=None, **_) -> str:
    action = str(parameters.get("action") or "analyze").lower()
    path = str(parameters.get("path") or "")
    try:
        if action == "analyze":
            result = analyze_video(path, parameters.get("scene_threshold", 0.35))
        elif action == "auto_edit":
            result = auto_edit(
                path,
                output=str(parameters.get("output") or ""),
                aspect=str(parameters.get("aspect") or "original"),
                vfx=str(parameters.get("vfx") or "clean"),
                remove_silence=bool(parameters.get("remove_silence", True)),
                clean_audio=bool(parameters.get("clean_audio", True)),
            )
        elif action == "extract_frames":
            result = extract_frames(
                path,
                output_dir=str(parameters.get("output") or ""),
                fps=float(parameters.get("fps") or 1.0),
            )
        elif action == "trim":
            result = trim_clip(
                path,
                float(parameters.get("start") or 0),
                float(parameters.get("end") or 0),
                output=str(parameters.get("output") or ""),
            )
        elif action == "join":
            result = join_clips(
                list(parameters.get("paths") or []),
                output=str(parameters.get("output") or ""),
            )
        elif action == "caption":
            result = add_caption(
                path,
                str(parameters.get("text") or ""),
                output=str(parameters.get("output") or ""),
            )
        elif action == "speed":
            result = set_speed(
                path,
                float(parameters.get("speed") or 1.0),
                output=str(parameters.get("output") or ""),
            )
        elif action == "resources_search":
            result = resources_search(str(parameters.get("query") or "video editor"))
        elif action == "resources_download":
            result = resources_download(
                str(parameters.get("url") or ""),
                filename=str(parameters.get("filename") or ""),
                sha256=str(parameters.get("sha256") or ""),
            )
        else:
            return f"Unknown video_editor action: {action}"
    except Exception as exc:
        return f"Video editor failed: {type(exc).__name__}: {exc}"
    return json.dumps(result, ensure_ascii=False, indent=2)


TOOL = {
    "name": "video_editor",
    "description": (
        "Pro video analysis and editing. action='analyze' detects scene cuts "
        "frame-by-frame, silence segments and metadata. action='auto_edit' "
        "removes silences, cleans background noise, boosts dialogue, applies "
        "a VFX/colour preset and exports (aspect: original/vertical/"
        "horizontal/square; vfx: none/cinematic/punch/clean/warm/mono). "
        "action='extract_frames' exports frames for inspection. Element edits: "
        "action='trim' (start/end), 'join' (paths), 'caption' (text), "
        "'speed' (0.25-4x). "
        "action='resources_search' searches GitHub for editing tools/"
        "resources; action='resources_download' downloads a GitHub file "
        "into the local resources folder (never auto-executed). The "
        "original video is never modified."
    ),
    "brief": "Analyse and auto-edit videos: cuts, silence removal, audio cleanup, VFX, export.",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {
                "type": "STRING",
                "enum": [
                    "analyze", "auto_edit", "extract_frames", "trim",
                    "join", "caption", "speed",
                    "resources_search", "resources_download",
                ],
            },
            "path": {"type": "STRING", "description": "Local video file path."},
            "output": {"type": "STRING", "description": "Output file/folder path."},
            "aspect": {"type": "STRING", "enum": ["original", "vertical", "horizontal", "square"]},
            "vfx": {"type": "STRING", "enum": list(_VFX_PRESETS)},
            "remove_silence": {"type": "BOOLEAN"},
            "clean_audio": {"type": "BOOLEAN"},
            "scene_threshold": {"type": "NUMBER"},
            "fps": {"type": "NUMBER"},
            "start": {"type": "NUMBER", "description": "Trim start seconds."},
            "end": {"type": "NUMBER", "description": "Trim end seconds."},
            "paths": {
                "type": "ARRAY",
                "items": {"type": "STRING"},
                "description": "Clip paths to join, in order.",
            },
            "text": {"type": "STRING", "description": "Caption text."},
            "speed": {"type": "NUMBER", "description": "0.25 to 4.0."},
            "query": {"type": "STRING", "description": "GitHub search query."},
            "url": {"type": "STRING", "description": "GitHub download URL."},
            "filename": {"type": "STRING"},
            "sha256": {"type": "STRING"},
        },
        "required": ["action"],
    },
    "handler": video_editor,
}
