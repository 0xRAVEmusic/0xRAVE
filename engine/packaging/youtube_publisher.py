"""
0xRAVE YouTube Data API v3 Publisher (OAuth 2.0 Desktop Flow).

Safety-first design:
  - Hard-locks OAuth credentials to the verified 0xRAVE Brand Account channel ID
    (UCp5lyeRQ8SjZM6KrjjjEzMA / @0xRAVEmusic) BEFORE any write call so uploads can
    NEVER hit another channel on the same Google account.
  - Supports `--dry-run`, resumable chunked uploads, custom thumbnails, playlist
    insertion, scheduled `publishAt`, top-level comments, and idempotent receipts.
  - Credentials live exclusively under `secrets/` (hard-ignored in `.gitignore`).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

EXPECTED_CHANNEL_ID = "UCp5lyeRQ8SjZM6KrjjjEzMA"
EXPECTED_HANDLE = "@0xRAVEmusic"
DEFAULT_PLAYLIST_ID = "PLKZmfKX0-Fyw"
MUSIC_CATEGORY_ID = "10"

SCOPES = [
    "https://www.googleapis.com/auth/youtube",
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]


def _import_google_sdk():
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:
        raise RuntimeError(
            "YouTube API SDK not installed. Run: "
            "pip install google-api-python-client google-auth-oauthlib google-auth-httplib2"
        ) from exc
    return Request, Credentials, InstalledAppFlow, build, MediaFileUpload


def find_client_secret(secrets_dir: Path) -> Path:
    """Locate client_secret.json (or Google's downloaded client_secret_*.json) inside secrets/."""
    canonical = secrets_dir / "client_secret.json"
    if canonical.exists():
        return canonical
    matches = sorted(secrets_dir.glob("client_secret*.json"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"No OAuth client secret found in {secrets_dir}. "
        "Download your Desktop App OAuth JSON from Google Cloud Console and save it as "
        f"{canonical}"
    )


def get_youtube_service(
    root: Path,
    force_reauth: bool = False,
    expected_channel_id: str = EXPECTED_CHANNEL_ID,
) -> tuple[Any, dict]:
    """Authenticate via OAuth 2.0, cache token under secrets/youtube_token.json, and verify channel lock."""
    Request, Credentials, InstalledAppFlow, build, _ = _import_google_sdk()
    secrets_dir = root / "secrets"
    secrets_dir.mkdir(parents=True, exist_ok=True)
    token_path = secrets_dir / "youtube_token.json"

    creds = None
    if token_path.exists() and not force_reauth:
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token and not force_reauth:
            creds.refresh(Request())
        else:
            client_secret = find_client_secret(secrets_dir)
            flow = InstalledAppFlow.from_client_secrets_file(str(client_secret), SCOPES)
            creds = flow.run_local_server(port=0, prompt="consent", access_type="offline")
        token_path.write_text(creds.to_json(), encoding="utf-8")

    youtube = build("youtube", "v3", credentials=creds)
    ch_info = verify_channel_lock(youtube, expected_channel_id=expected_channel_id)
    return youtube, ch_info


def verify_channel_lock(youtube: Any, expected_channel_id: str = EXPECTED_CHANNEL_ID) -> dict:
    """Hard safety lock: abort if OAuth token does not point to the exact 0xRAVE channel."""
    resp = youtube.channels().list(part="snippet,statistics", mine=True).execute()
    items = resp.get("items", [])
    if not items:
        raise RuntimeError("OAuth account has no active YouTube channel selected.")
    ch = items[0]
    ch_id = ch["id"]
    snippet = ch.get("snippet", {})
    title = snippet.get("title", "")
    custom_url = snippet.get("customUrl", "")

    if expected_channel_id and ch_id != expected_channel_id:
        raise RuntimeError(
            f"CHANNEL LOCK ABORT: OAuth token authorized channel '{title}' ({custom_url}, ID={ch_id}), "
            f"NOT expected 0xRAVE channel (ID={expected_channel_id}). "
            "Re-run `python 0xrave.py yt-auth --force` and pick the '0xRAVE' Brand Account!"
        )
    return {
        "channel_id": ch_id,
        "title": title,
        "custom_url": custom_url,
        "subscribers": ch.get("statistics", {}).get("subscriberCount", "0"),
        "videos": ch.get("statistics", {}).get("videoCount", "0"),
    }


def _resumable_upload(youtube: Any, body: dict, video_path: Path, on_progress=None) -> str:
    _, _, _, _, MediaFileUpload = _import_google_sdk()
    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=8 * 1024 * 1024,  # 8 MB resumable chunks
        resumable=True,
    )
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        status, response = req.next_chunk()
        if status and on_progress:
            on_progress(int(status.progress() * 100))
    if on_progress:
        on_progress(100)
    return response["id"]


def _build_video_body(
    title: str,
    description: str,
    tags: list[str],
    privacy: str,
    publish_at: str | None = None,
) -> dict:
    # YouTube requires privacyStatus='private' when publishAt is set
    effective_privacy = "private" if publish_at else privacy
    status_obj: dict[str, Any] = {
        "privacyStatus": effective_privacy,
        "selfDeclaredMadeForKids": False,
        "embeddable": True,
        "publicStatsViewable": True,
        "containsSyntheticMedia": False,  # 100% deterministic Python DSP math, 0% AI audio
    }
    if publish_at:
        status_obj["publishAt"] = publish_at

    # Enforce YouTube's 500-char combined tag safety guard
    clean_tags: list[str] = []
    used = 0
    for t in tags:
        t = str(t).strip()
        if not t:
            continue
        cost = len(t) + (2 if " " in t else 0) + (1 if clean_tags else 0)
        if used + cost <= 480:
            clean_tags.append(t)
            used += cost

    return {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": clean_tags,
            "categoryId": MUSIC_CATEGORY_ID,
            "defaultLanguage": "en-US",
            "defaultAudioLanguage": "en-US",
        },
        "status": status_obj,
    }


def _set_thumbnail(youtube: Any, video_id: str, thumb_path: Path) -> None:
    _, _, _, _, MediaFileUpload = _import_google_sdk()
    media = MediaFileUpload(str(thumb_path), mimetype="image/png")
    youtube.thumbnails().set(videoId=video_id, media_body=media).execute()


def _add_to_playlist(youtube: Any, video_id: str, playlist_id: str) -> None:
    youtube.playlistItems().insert(
        part="snippet",
        body={
            "snippet": {
                "playlistId": playlist_id,
                "resourceId": {"kind": "youtube#video", "videoId": video_id},
            }
        },
    ).execute()


def _post_top_comment(youtube: Any, video_id: str, text: str) -> str:
    resp = youtube.commentThreads().insert(
        part="snippet",
        body={
            "snippet": {
                "videoId": video_id,
                "topLevelComment": {"snippet": {"textOriginal": text}},
            }
        },
    ).execute()
    return resp["id"]


def publish_render_dir(
    root: Path,
    render_dir: Path,
    mode: str = "both",
    privacy: str = "unlisted",
    publish_at: str | None = None,
    thumbnail_choice: str = "A",
    playlist_id: str = DEFAULT_PLAYLIST_ID,
    post_comment: bool = False,
    dry_run: bool = False,
    on_log=None,
) -> dict:
    """
    Publish Long (16:9) and/or Short (9:16) from a rendered 0xRAVE track directory.
    Returns structured receipt with live URLs & Studio deep links.
    """
    log = on_log or (lambda msg: None)
    render_dir = Path(render_dir)
    meta_path = render_dir / "publish_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    long_mp4 = render_dir / "long_16x9_1080p60.mp4"
    short_mp4 = render_dir / "short_9x16_1080p60.mp4"
    thumb_path = render_dir / (f"thumb_{thumbnail_choice.upper()}.png")

    plan: dict[str, Any] = {
        "track_id": meta.get("track_id"),
        "title": meta.get("title"),
        "mode": mode,
        "privacy": "private (scheduled)" if publish_at else privacy,
        "publish_at": publish_at,
        "playlist_id": playlist_id,
        "estimated_quota_units": 0,
        "dry_run": dry_run,
    }

    yt_long = meta["youtube_long"]
    yt_short = meta["short_vertical"]

    if mode in ("long", "both"):
        if not long_mp4.exists():
            raise FileNotFoundError(f"Missing Long video: {long_mp4}")
        if not thumb_path.exists():
            raise FileNotFoundError(f"Missing Thumbnail: {thumb_path}")
        if "<PASTE_PLAYLIST_ID>" in yt_long["description"]:
            raise ValueError("publish_meta.json still contains <PASTE_PLAYLIST_ID> placeholder!")
        plan["long_file"] = str(long_mp4)
        plan["long_mb"] = round(long_mp4.stat().st_size / (1024 * 1024), 2)
        plan["long_title"] = yt_long["title"]
        plan["thumbnail"] = str(thumb_path)
        plan["estimated_quota_units"] += 1600 + 50 + (50 if playlist_id else 0) + (50 if post_comment else 0)

    if mode in ("short", "both"):
        if not short_mp4.exists():
            raise FileNotFoundError(f"Missing Short video: {short_mp4}")
        plan["short_file"] = str(short_mp4)
        plan["short_mb"] = round(short_mp4.stat().st_size / (1024 * 1024), 2)
        plan["short_title"] = yt_short["youtube_shorts_title"]
        plan["estimated_quota_units"] += 1600 + (50 if post_comment else 0)

    if dry_run:
        secrets_dir = root / "secrets"
        plan["client_secret_present"] = any(secrets_dir.glob("client_secret*.json"))
        plan["token_present"] = (secrets_dir / "youtube_token.json").exists()
        if plan["token_present"]:
            _, ch_info = get_youtube_service(root)
            plan["verified_channel"] = ch_info
        return plan

    youtube, ch_info = get_youtube_service(root)
    log(f"Channel lock verified: {ch_info['title']} ({ch_info['custom_url']}, ID={ch_info['channel_id']})")

    receipt: dict[str, Any] = {
        "uploaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "channel": ch_info,
        "track_id": meta.get("track_id"),
        "title": meta.get("title"),
        "privacy": "scheduled" if publish_at else privacy,
        "publish_at": publish_at,
    }

    if mode in ("long", "both"):
        log(f"Uploading Long 16:9 ({plan['long_mb']} MB): {yt_long['title']}")
        body_long = _build_video_body(
            title=yt_long["title"],
            description=yt_long["description"],
            tags=yt_long.get("tags", []),
            privacy=privacy,
            publish_at=publish_at,
        )
        last_pct = [-1]

        def _prog_l(pct: int):
            if pct >= last_pct[0] + 10 or pct == 100:
                last_pct[0] = pct
                log(f"  Long upload: {pct}%")

        long_id = _resumable_upload(youtube, body_long, long_mp4, on_progress=_prog_l)
        log(f"  Long uploaded -> https://youtu.be/{long_id}")

        _set_thumbnail(youtube, long_id, thumb_path)
        log(f"  Thumbnail set -> {thumb_path.name}")

        if playlist_id:
            _add_to_playlist(youtube, long_id, playlist_id)
            log(f"  Added to playlist -> https://www.youtube.com/playlist?list={playlist_id}")

        comment_id = None
        if post_comment and yt_long.get("pinned_comment"):
            comment_id = _post_top_comment(youtube, long_id, yt_long["pinned_comment"])
            log(f"  Top comment posted (pin in Studio) -> {comment_id}")

        receipt["long"] = {
            "video_id": long_id,
            "watch_url": f"https://www.youtube.com/watch?v={long_id}",
            "studio_edit_url": f"https://studio.youtube.com/video/{long_id}/edit",
            "thumbnail": thumb_path.name,
            "playlist_id": playlist_id,
            "comment_id": comment_id,
            "studio_manual_polish": [
                "Optional: Upload thumb_B.png under 'Test & compare' for A/B thumbnail testing",
                "Add End Screen (Playlist + Subscribe)",
                "Pin top comment & assign as Home Tab Channel Trailer once Public",
            ],
        }

    if mode in ("short", "both"):
        log(f"Uploading Short 9:16 ({plan['short_mb']} MB): {yt_short['youtube_shorts_title']}")
        body_short = _build_video_body(
            title=yt_short["youtube_shorts_title"],
            description=yt_short["youtube_shorts_description"],
            tags=yt_long.get("tags", [])[:12] + ["shorts"],
            privacy=privacy,
            publish_at=publish_at,
        )
        last_pct_s = [-1]

        def _prog_s(pct: int):
            if pct >= last_pct_s[0] + 20 or pct == 100:
                last_pct_s[0] = pct
                log(f"  Short upload: {pct}%")

        short_id = _resumable_upload(youtube, body_short, short_mp4, on_progress=_prog_s)
        log(f"  Short uploaded -> https://youtube.com/shorts/{short_id}")

        s_comment_id = None
        if post_comment and yt_short.get("pinned_comment"):
            s_comment_id = _post_top_comment(youtube, short_id, yt_short["pinned_comment"])
            log(f"  Short top comment posted (pin in Studio) -> {s_comment_id}")

        receipt["short"] = {
            "video_id": short_id,
            "shorts_url": f"https://www.youtube.com/shorts/{short_id}",
            "studio_edit_url": f"https://studio.youtube.com/video/{short_id}/edit",
            "comment_id": s_comment_id,
            "studio_manual_polish": [
                "Attach Long track as 'Related video' in Studio Edit before publishing",
                "Pin top comment once Public",
            ],
        }

    receipt_path = render_dir / "youtube_upload_receipt.json"
    if receipt_path.exists():
        try:
            prev = json.loads(receipt_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and prev.get("track_id") == receipt.get("track_id"):
                for k in ("long", "short"):
                    if k in prev and k not in receipt:
                        receipt[k] = prev[k]
        except Exception:
            pass
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    receipt["receipt_path"] = str(receipt_path)
    return receipt
