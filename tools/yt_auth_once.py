#!/usr/bin/env python3
"""
최초 1회 로컬 PC에서 실행해 YouTube Data API v3 무인 업로드용 YT_REFRESH_TOKEN을 발급받는 독립 스크립트.

원칙:
- 디스크에 어떤 토큰 JSON 파일도 저장하지 않는다.
- access_type="offline", prompt="consent"를 강제 지정해 refresh_token 발급을 보장한다.
- 발급된 refresh_token만 터미널에 1회 출력한다 (GitHub Secrets의 YT_REFRESH_TOKEN에 등록).
"""

import getpass
import os
import sys

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",
]


def main():
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError:
        print(
            "[오류] google-auth-oauthlib 패키지가 필요합니다.\n"
            "설치: pip install google-auth-oauthlib google-api-python-client google-auth-httplib2",
            file=sys.stderr,
        )
        raise SystemExit(1)

    client_id = (os.getenv("YT_CLIENT_ID") or "").strip()
    if not client_id:
        client_id = input("YT_CLIENT_ID 입력: ").strip()

    client_secret = (os.getenv("YT_CLIENT_SECRET") or "").strip()
    if not client_secret:
        client_secret = getpass.getpass("YT_CLIENT_SECRET 입력 (화면 비표시): ").strip()

    if not client_id or not client_secret:
        print("[오류] YT_CLIENT_ID와 YT_CLIENT_SECRET을 모두 입력해야 합니다.", file=sys.stderr)
        raise SystemExit(1)

    client_config = {
        "installed": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": ["http://localhost"],
        }
    }

    flow = InstalledAppFlow.from_client_config(client_config, scopes=SCOPES)
    creds = flow.run_local_server(
        port=0,
        access_type="offline",
        prompt="consent",
        include_granted_scopes="true",
    )

    refresh_token = str(getattr(creds, "refresh_token", "") or "").strip()
    if not refresh_token:
        print(
            "\n[경고] refresh_token이 비어 있습니다.\n"
            "해결 방법:\n"
            "1) https://myaccount.google.com/permissions 에서 이 앱의 액세스 권한을 해제하세요.\n"
            "2) 이 스크립트를 다시 실행하여 처음부터 권한을 승인하세요.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    print("\n================ YT_REFRESH_TOKEN (GitHub Secret 등록용) ================")
    print(refresh_token)
    print("========================================================================")
    print("※ 디스크에 어떤 토큰 파일도 저장하지 않았습니다. 복사 후 터미널 창을 닫아주세요.")


if __name__ == "__main__":
    main()
