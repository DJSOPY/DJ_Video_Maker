import subprocess, sys, os, tempfile, shutil, json, re
from pathlib import Path
import numpy as np
from scipy.signal import correlate, stft
from scipy.ndimage import median_filter

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))  # 同じフォルダの lipsync_pro.py / vocal_sync.py を確実に見つける
CONFIG_DIR = Path.home() / ".dj_video_maker"
CONFIG_DIR.mkdir(exist_ok=True)
CONFIG_FILE = CONFIG_DIR / "config.json"
try:
    _numba_cache = CONFIG_DIR / "numba_cache"
    _numba_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_numba_cache))
except OSError:
    try:
        _numba_cache = Path(tempfile.gettempdir()) / f"djvm_numba_{os.getuid()}"
        _numba_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("NUMBA_CACHE_DIR", str(_numba_cache))
    except OSError:
        pass

def load_config():
    if CONFIG_FILE.exists():
        try: return json.loads(CONFIG_FILE.read_text())
        except: return {}
    return {}

def save_config(config):
    CONFIG_FILE.write_text(json.dumps(config, ensure_ascii=False, indent=2))

# ─── yt-dlp の YouTube ボット判定回避（ログイン済みブラウザのCookieを使う）───
# 全yt-dlp呼び出しに *YTDLP_COOKIE_ARGS を差し込む。mainで設定値を反映する。
YTDLP_COOKIE_ARGS = []

def detect_browsers():
    """macOSでインストール済みの主要ブラウザ名を返す（yt-dlp --cookies-from-browser 用）"""
    apps = [
        ("chrome",  "/Applications/Google Chrome.app"),
        ("brave",   "/Applications/Brave Browser.app"),
        ("edge",    "/Applications/Microsoft Edge.app"),
        ("firefox", "/Applications/Firefox.app"),
        ("safari",  "/Applications/Safari.app"),
    ]
    found = [name for name, p in apps if Path(p).exists()]
    if "safari" not in found:
        found.append("safari")  # Safariは標準搭載なので常に候補に
    return found

_CHROMIUM_DIRS_MAC = {
    "chrome": "Google/Chrome",
    "brave":  "BraveSoftware/Brave-Browser",
    "edge":   "Microsoft Edge",
}
# YouTube（Google）にログインしている時だけ存在するCookie名
_YT_LOGIN_NAMES = ("LOGIN_INFO", "SAPISID", "__Secure-3PSID", "__Secure-1PSID", "SID")


def pick_logged_in_profile(browser):
    """Chrome系ブラウザで「YouTubeにログインしている Cookies ファイル」を探し、
    そのファイルが入っている**フォルダ**を返す（プロフィールのフォルダではない）。

    なぜフォルダまで絞るのか（2026-11-09 anc のログで判明）:
      最初の版はプロフィール（…/Chrome/Default）を返していた。ところが yt-dlp は
      渡されたフォルダの**中を全部たどって**「Cookies」という名前のファイルを集め、
      いちばん最近更新された1つを読む（yt_dlp/cookies.py: _find_files は os.walk、
      _newest は更新時刻が最大のもの）。1つのプロフィールの中にも Cookies は
      複数あり（本体の Default/Network/Cookies のほか、拡張機能やアプリごとの
      保存領域にも同名ファイルができる）、そちらが後から更新された瞬間は
      小さい方（Cookie 30個・未ログイン）を掴んで 403 になる。
      実際「🔐 Default に固定」と出たあとも、同じ実行の中で
      Extracted 3153 → 30 → 30 → 3153 と入れ替わり、30の曲だけ失敗していた。
      → 「Cookies が1つしか無いフォルダ」を渡せば、yt-dlp に選ぶ余地が無くなる。
      （macOSでは復号の鍵はキーチェーンから取るので、渡すフォルダが
        プロフィール直下でなくても復号には影響しない）

    戻り値: フォルダのパス（見つからなければ None ＝従来どおり自動選択）
    """
    import sqlite3, shutil as _sh, tempfile as _tf
    sub = _CHROMIUM_DIRS_MAC.get(browser)
    if not sub or sys.platform != "darwin":
        return None
    root = Path.home() / "Library" / "Application Support" / sub
    if not root.is_dir():
        return None
    best = None   # (ログインCookie数, YouTubeのCookie数, 全Cookie数, フォルダ)
    for cur_root, dirs, files in os.walk(root):
        if Path(cur_root) == root:
            dirs[:] = [d for d in dirs if d not in ("Guest Profile", "System Profile")]
        if "Cookies" not in files:
            continue
        db = Path(cur_root) / "Cookies"
        try:
            with _tf.TemporaryDirectory(prefix="djvm_ck_") as td:
                cp = Path(td) / "Cookies"
                _sh.copy2(db, cp)                 # 使用中のDBは直接開かずコピーを読む
                con = sqlite3.connect(f"file:{cp}?mode=ro", uri=True)
                try:
                    cur = con.cursor()
                    total = cur.execute("SELECT count(*) FROM cookies").fetchone()[0]
                    yt = cur.execute("SELECT count(*) FROM cookies WHERE host_key LIKE '%youtube.com'").fetchone()[0]
                    q = ",".join("?" * len(_YT_LOGIN_NAMES))
                    login = cur.execute(
                        f"SELECT count(*) FROM cookies WHERE host_key LIKE '%youtube.com' AND name IN ({q})",
                        _YT_LOGIN_NAMES).fetchone()[0]
                finally:
                    con.close()
        except Exception:
            continue
        cand = (login, yt, total, str(cur_root))
        if best is None or cand[:3] > best[:3]:
            best = cand
    if best is None or best[0] == 0:
        return None          # ログイン済みのCookieが見当たらない → 従来の自動選択に任せる
    return best[3]


_PINNED_PROFILE = {}      # ブラウザ名 → ログイン済み Cookies ファイルの入っているフォルダ
_COOKIE_PIN_ROOT = CONFIG_DIR / "cookie_pin"


def _refresh_cookie_pin(b):
    """ログイン済みの Cookies ファイルを、自分専用のフォルダへ写して、そのフォルダを返す。

    なぜ写しを使うのか（2026-11-16 anc のログで判明）:
      前の版は「ログイン済みの Cookies が入っているフォルダ」を yt-dlp に渡していた。
      Cookies が Default/Network/ にあるMacではそれで1つに絞れるが、
      anc のMacでは Default/ の直下にあり、渡すフォルダが「Default」になった。
      yt-dlp は渡されたフォルダの**中を全部たどって**一番新しい Cookies を読むので、
      Default の下にある別の小さい Cookies（30個・未ログイン）をまた掴み、
      🔐固定と表示されたまま 6曲中5曲が Extracted 30 → 403 になった。
      Chromeのフォルダ構成はMacごとに違い、どこを渡しても他のファイルが
      混ざり得る。そこで「Cookies が1個しか無い自分のフォルダ」に写して渡す。
      これなら yt-dlp が選ぶ余地は構成に関係なく無い。
      （yt-dlp 自身も読む前に一時フォルダへコピーしているので、写しを読むこと自体は
        元と同じ。値は暗号化されたままで、復号の鍵はmacOSのキーチェーンにある）
    写しは毎回のダウンロード直前に取り直す（Cookieは更新されるため）。
    戻り値: 写しのフォルダ（失敗時は None ＝従来どおりブラウザ名だけを渡す）
    """
    import shutil as _sh
    src_dir = _PINNED_PROFILE.get(b)
    if not src_dir:
        return None
    src = Path(src_dir) / "Cookies"
    try:
        if not src.is_file():
            return None
        dst_dir = _COOKIE_PIN_ROOT / b
        dst_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(_COOKIE_PIN_ROOT, 0o700); os.chmod(dst_dir, 0o700)
        except OSError:
            pass
        for old in dst_dir.iterdir():                 # 余計なファイルが残らないように
            if old.name != "Cookies":
                try:
                    old.unlink()
                except OSError:
                    pass
        tmp = _COOKIE_PIN_ROOT / f".{b}.tmp"
        _sh.copy2(src, tmp)
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, dst_dir / "Cookies")          # 読んでいる最中に半端な状態を見せない
        return str(dst_dir)
    except Exception:
        return None


def _cleanup_cookie_pin():
    import shutil as _sh
    _sh.rmtree(_COOKIE_PIN_ROOT, ignore_errors=True)


import atexit as _atexit
_atexit.register(_cleanup_cookie_pin)


def cookie_args_from_config(config):
    b = config.get("cookies_browser")
    if b and b != "none":
        if b in _CHROMIUM_DIRS_MAC:
            if b not in _PINNED_PROFILE:
                try:
                    # 前回の実行が強制終了した時の古い写しが残っていたら消す
                    import shutil as _sh0
                    _sh0.rmtree(_COOKIE_PIN_ROOT / b, ignore_errors=True)
                except Exception:
                    pass
                try:
                    _PINNED_PROFILE[b] = pick_logged_in_profile(b)
                except Exception:
                    _PINNED_PROFILE[b] = None
                if _PINNED_PROFILE[b] and _refresh_cookie_pin(b):
                    try:
                        _rel = str((Path(_PINNED_PROFILE[b]) / "Cookies").relative_to(
                            Path.home() / "Library" / "Application Support" / _CHROMIUM_DIRS_MAC[b]))
                    except Exception:
                        _rel = "Cookies"
                    print(f"  🔐 {b} の「{_rel}」だけを使います"
                          f"（YouTubeログイン済みのファイルを写して固定）")
            if _PINNED_PROFILE[b]:
                _pin = _refresh_cookie_pin(b)
                if _pin:
                    return ["--cookies-from-browser", f"{b}:{_pin}"]
        return ["--cookies-from-browser", b]
    return []


def _refresh_cookie_args():
    """yt-dlp を呼ぶ直前に、Cookieの写しを最新に取り直す。"""
    for i in range(len(YTDLP_COOKIE_ARGS) - 1):
        if YTDLP_COOKIE_ARGS[i] == "--cookies-from-browser":
            b = YTDLP_COOKIE_ARGS[i + 1].split(":", 1)[0]
            if _PINNED_PROFILE.get(b):
                _refresh_cookie_pin(b)


def ytdlp_run(args, **kw):
    """yt-dlp を実行する唯一の入口。Cookieの取り出しに失敗したら
    自動で「Cookie無し」に切り替えてやり直す。

    なぜ必要か（配布時の最重要ポイント）:
      --cookies-from-browser は他人のMacで普通に失敗する。
        ・Safariを選んだが、ターミナルに「フルディスクアクセス」が無い
        ・そのブラウザでYouTubeにログインしていない
        ・ブラウザを消した / プロファイルが別の場所にある
      以前はここで失敗するとダウンロード自体が落ちてツールが停止していた。
      Cookieはボット判定回避のための「あれば良い」もので、必須ではないため、
      失敗したら黙ってCookie無しに落として続行する。
    """
    try:
        _ytdlp_preflight()
    except Exception:
        pass
    r = _ytdlp_once(args, **kw)
    if r.returncode == 0:
        return r
    # ★HTTP 403 は YouTube 側の一時的な拒否で、同じURLでも少し待つと
    #   通ることが多い（実例: 2026-07-28 仲間の環境で1回目403→即再実行で成功）。
    #   利用者に「もう一度作成して」と手を煩わせないため、1回だけ自動で待って
    #   やり直す。403以外（404や無効URL等）は待っても直らないので再試行しない。
    _err = ((getattr(r, "stderr", "") or "") +
            (getattr(r, "stdout", "") or "")) if kw.get("capture_output") else ""
    # ★capture_output を使わない呼び出し（映像DL本体など。yt-dlpの進捗を
    #   そのまま画面に流すため）では、Python側からエラー文を読めない。
    #   その場合は「終了コードが0以外」を再試行の合図にする。
    _retry = ("403" in _err or "Forbidden" in _err) if _err else (r.returncode != 0)
    if _retry:
        # ★ただ待ってやり直す前に、失敗の原因になり得るものを自分で直す。
        #   詳細ログ（2026-07〜11・全ダウンロード）では結果がCookieだけで決まっていた:
        #     ログイン済みのCookieを読めた時 → 164回中 失敗0回
        #     読めなかった時（30個前後）     → 11月は40回中 成功0回
        #   なので (1) まずCookieを点検して、ログイン情報の入ったファイルを探し直す。
        #   (2) Cookieが正しいのに失敗した時は、yt-dlp が古い可能性が高いので
        #       その場で1回だけ更新を試す（YouTubeの仕様変更は更新で直ることが多い）。
        #   どちらかで状況が変わったら待たずにやり直し、何も変わらなければ従来どおり待つ。
        _changed = False
        try:
            _changed = _selfheal_before_retry()
        except Exception:
            _changed = False
        if _changed:
            print("  🔁 もう一度ダウンロードします...")
        else:
            print("  ⏳ ダウンロードに失敗しました → 15秒待って自動でやり直します...")
            _sleep_time.sleep(15)
        r = _ytdlp_once(args, **kw)
    return r


def _cookie_db_stats(path):
    """Cookies ファイルの (全Cookie数, YouTubeのログイン用Cookie数)。読めなければ None。"""
    import sqlite3, shutil as _sh, tempfile as _tf
    try:
        with _tf.TemporaryDirectory(prefix="djvm_ck_") as td:
            cp = Path(td) / "Cookies"
            _sh.copy2(path, cp)
            con = sqlite3.connect(f"file:{cp}?mode=ro", uri=True)
            try:
                cur = con.cursor()
                total = cur.execute("SELECT count(*) FROM cookies").fetchone()[0]
                q = ",".join("?" * len(_YT_LOGIN_NAMES))
                login = cur.execute(
                    f"SELECT count(*) FROM cookies WHERE host_key LIKE '%youtube.com' AND name IN ({q})",
                    _YT_LOGIN_NAMES).fetchone()[0]
            finally:
                con.close()
        return int(total), int(login)
    except Exception:
        return None


_YTDLP_UPDATE_TRIED = False

# ★2026-11-28 ancさんのMacで7曲すべてダウンロード失敗。
#   原因: YouTube が 2026-11-23 にプレーヤーを変え、yt-dlp 2026.07.04 では
#   「a.addOnDisposeCallback is not a function」→ 403 になる（yt-dlp 2026.11.23 で対応済み）。
#   ところが pip で入った yt-dlp は更新が効かないことがあり（しかも 2026.11.23 以降は
#   Python 3.11 以上が必要）、4か月以上古いまま残っていた。
#   そこで Python に頼らない単体版（yt-dlp_macos・公式配布）を ~/.dj_video_maker/bin に置き、
#   入っている yt-dlp のうち「いちばん新しい方」を使うようにする。
#   ★2026-11-28 さらに nightly（毎日の開発版）を使う。YouTube の仕様変更への修正が
#   正式版より数日早く届く。nightly 自体に不具合があった時は正式版に切り替えて再試行する。
_STATIC_YTDLP = CONFIG_DIR / "bin" / "yt-dlp"            # nightly（単体版）
_STATIC_YTDLP_URL = ("https://github.com/yt-dlp/yt-dlp-nightly-builds/releases/latest/"
                     "download/yt-dlp_macos")
_STABLE_YTDLP = CONFIG_DIR / "bin" / "yt-dlp-stable"     # 予備の正式版（単体版）
_STABLE_YTDLP_URL = "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_macos"
_YTDLP_NIGHTLY_LAG_DAYS = 3        # 普段は「最新nightlyより3日以上古い」時だけ入れ替える
_YTDLP_FORCE = None                # 正式版に切り替えた時の固定先
_YTDLP_STABLE_TRIED = False
_YTDLP_EXE = None
_YTDLP_EXE_VER = ""
_YTDLP_PREFLIGHT_DONE = False


def _ytdlp_ver_of(exe):
    try:
        out = subprocess.run([str(exe), "--version"], capture_output=True, text=True,
                             timeout=90).stdout.strip()
    except Exception:
        return ""
    return out if re.match(r"^\d{4}\.\d{1,2}\.\d{1,2}", out or "") else ""


def _ytdlp_ver_key(v):
    try:
        return tuple(int(x) for x in str(v).strip().split(".")[:4])
    except Exception:
        return (0,)


def _ytdlp_exe(refresh=False):
    """使う yt-dlp の実体パス。PATH上のものと単体版のうち、版が新しい方。"""
    global _YTDLP_EXE, _YTDLP_EXE_VER
    if _YTDLP_EXE and not refresh:
        return _YTDLP_EXE
    if _YTDLP_FORCE:
        _YTDLP_EXE = _YTDLP_FORCE
        _YTDLP_EXE_VER = _ytdlp_ver_of(_YTDLP_FORCE)
        os.environ["DJVM_YTDLP"] = _YTDLP_EXE
        return _YTDLP_EXE
    import shutil as _sh
    cands = []
    p = _sh.which("yt-dlp")
    if p:
        cands.append(p)
    try:
        if _STATIC_YTDLP.is_file() and os.access(str(_STATIC_YTDLP), os.X_OK):
            if not p or os.path.realpath(p) != os.path.realpath(str(_STATIC_YTDLP)):
                cands.append(str(_STATIC_YTDLP))
    except Exception:
        pass
    best, bestv = None, ""
    for c in cands:
        v = _ytdlp_ver_of(c)
        if v and (best is None or _ytdlp_ver_key(v) > _ytdlp_ver_key(bestv)):
            best, bestv = c, v
    _YTDLP_EXE = best or p or "yt-dlp"
    _YTDLP_EXE_VER = bestv
    os.environ["DJVM_YTDLP"] = _YTDLP_EXE
    return _YTDLP_EXE


def _latest_ytdlp_tag():
    """最新 nightly の版（例 2026.11.27.233512）。分からなければ ""。"""
    try:
        r = subprocess.run(["curl", "-sI", "-m", "10",
                            "https://github.com/yt-dlp/yt-dlp-nightly-builds/releases/latest"],
                           capture_output=True, text=True, timeout=20)
        m = re.search(r"(?im)^location:.*/tag/([0-9][0-9.]*)", r.stdout or "")
        if m:
            return m.group(1).strip().rstrip(".")
    except Exception:
        pass
    # 予備: PyPI（nightly は「2026.11.27.233512.dev0」の形で載る）
    try:
        r = subprocess.run(["curl", "-s", "-m", "10", "https://pypi.org/pypi/yt-dlp/json"],
                           capture_output=True, text=True, timeout=20)
        d = json.loads(r.stdout or "{}")
        vs = [re.sub(r"\.dev\d+$", "", k) for k, files in (d.get("releases") or {}).items()
              if files and re.match(r"^\d{4}\.\d{1,2}\.\d{1,2}(\.\d+)?(\.dev\d+)?$", k)]
        return max(vs, key=_ytdlp_ver_key) if vs else ""
    except Exception:
        return ""


def _ytdlp_days(v):
    """版の日付（日数）。不明なら None。"""
    try:
        import datetime as _dt
        y, m, d = (int(x) for x in str(v).split(".")[:3])
        return _dt.date(y, m, d).toordinal()
    except Exception:
        return None


def _install_static_ytdlp(url=None, dest=None):
    """公式の単体版 yt-dlp を置く（既定: nightly → ~/.dj_video_maker/bin/yt-dlp）。成功したら版を返す。"""
    if sys.platform != "darwin":
        return ""
    url = url or _STATIC_YTDLP_URL
    dest = Path(dest or _STATIC_YTDLP)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if tmp.exists():
            tmp.unlink()
        r = subprocess.run(["curl", "-fsSL", "--retry", "2", "-m", "300",
                            "-o", str(tmp), url],
                           capture_output=True, text=True, timeout=330)
        if r.returncode != 0 or not tmp.is_file() or tmp.stat().st_size < 5_000_000:
            raise RuntimeError((r.stderr or "").strip()[-200:] or "download failed")
        os.chmod(str(tmp), 0o755)
        try:
            subprocess.run(["xattr", "-c", str(tmp)], capture_output=True, timeout=30)
        except Exception:
            pass
        v = _ytdlp_ver_of(tmp)
        if not v:
            try:
                subprocess.run(["codesign", "-s", "-", "--force", str(tmp)],
                               capture_output=True, timeout=60)
            except Exception:
                pass
            v = _ytdlp_ver_of(tmp)
        if not v:
            raise RuntimeError("起動できませんでした")
        os.replace(str(tmp), str(dest))
        return v
    except Exception as e:
        print(f"     （yt-dlp 単体版の取得に失敗: {e}）")
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        return ""


def _update_ytdlp_now(target=""):
    """yt-dlp を最新 nightly に入れ替える（1回の実行につき1回だけ）。新しくなったら True。"""
    global _YTDLP_UPDATE_TRIED
    if _YTDLP_UPDATE_TRIED or _YTDLP_FORCE:
        return False
    _YTDLP_UPDATE_TRIED = True
    _ytdlp_exe(refresh=True)
    before = _YTDLP_EXE_VER
    if not target:
        target = _latest_ytdlp_tag()
    if target and before and _ytdlp_ver_key(before) >= _ytdlp_ver_key(target):
        return False                      # すでに最新
    print(f"  🔄 yt-dlp を最新の nightly に更新します（いま {before or '?'}"
          f"{' → ' + target if target else ''}・1〜2分かかることがあります）...")
    _install_static_ytdlp()
    _ytdlp_exe(refresh=True)
    after = _YTDLP_EXE_VER
    if after and (not before or _ytdlp_ver_key(after) > _ytdlp_ver_key(before)):
        print(f"     ✓ yt-dlp を更新しました（{before or '?'} → {after}）")
        return True
    print(f"     （yt-dlp は {before or '?'} のまま変わりませんでした）")
    return False


def _fallback_to_stable_ytdlp():
    """nightly で失敗が続く時の保険: 正式版（単体版）に切り替える。切り替えたら True。"""
    global _YTDLP_FORCE, _YTDLP_STABLE_TRIED
    if _YTDLP_STABLE_TRIED or _YTDLP_FORCE:
        return False
    _YTDLP_STABLE_TRIED = True
    exe = _ytdlp_exe()
    if os.path.realpath(exe) != os.path.realpath(str(_STATIC_YTDLP)):
        return False                      # nightly を使っていない
    v = _ytdlp_ver_of(_STABLE_YTDLP) if _STABLE_YTDLP.is_file() else ""
    if not v or (_ytdlp_days(v) or 0) < (_ytdlp_days(_YTDLP_EXE_VER) or 0) - 45:
        v = _install_static_ytdlp(_STABLE_YTDLP_URL, _STABLE_YTDLP)
    if not v:
        return False
    nv = _YTDLP_EXE_VER
    _YTDLP_FORCE = str(_STABLE_YTDLP)
    _ytdlp_exe(refresh=True)
    print(f"  🛟 nightly 版（{nv or '?'}）で失敗したので、この実行は正式版 {v} で試します")
    return True


def _ytdlp_preflight():
    """その実行で最初のダウンロードの前に1回だけ: 版を表示し、古ければ先に更新する。
    （以前は「失敗してから」更新していたので、1曲目が必ず無駄に失敗していた）"""
    global _YTDLP_PREFLIGHT_DONE
    import time
    if _YTDLP_PREFLIGHT_DONE:
        return
    _YTDLP_PREFLIGHT_DONE = True
    exe = _ytdlp_exe()
    cur = _YTDLP_EXE_VER
    where = ("nightly単体版" if os.path.realpath(exe) == os.path.realpath(str(_STATIC_YTDLP))
             else exe)
    print(f"  🧰 yt-dlp {cur or '?'}（{where}）")
    stamp = CONFIG_DIR / "ytdlp_latest_check"
    try:
        if stamp.exists() and time.time() - stamp.stat().st_mtime < 6 * 3600:
            return          # 6時間以内に確認済み（最新だった or 更新を試した）
    except Exception:
        pass
    latest = _latest_ytdlp_tag()
    try:
        stamp.touch()
    except Exception:
        pass
    old = False
    if latest and cur:
        dc, dl = _ytdlp_days(cur), _ytdlp_days(latest)
        if dc is not None and dl is not None:
            old = dl - dc >= _YTDLP_NIGHTLY_LAG_DAYS
        else:
            old = _ytdlp_ver_key(cur) < _ytdlp_ver_key(latest)
    elif cur:
        try:
            y, m = (int(x) for x in cur.split(".")[:2])
            lt = time.localtime()
            old = (lt.tm_year * 12 + lt.tm_mon) - (y * 12 + m) >= 2
        except Exception:
            old = False
    if old:
        print(f"  🆕 yt-dlp の新しい版があります（{cur} → {latest or '最新'}）"
              "。YouTubeの仕様変更に追いつくため、先に nightly に更新します")
        _update_ytdlp_now(target=latest)


def _selfheal_before_retry():
    """ダウンロード失敗の直後に呼ぶ。何か状況を変えられたら True。"""
    changed = False
    b = None
    for i in range(len(YTDLP_COOKIE_ARGS) - 1):
        if YTDLP_COOKIE_ARGS[i] == "--cookies-from-browser":
            b = YTDLP_COOKIE_ARGS[i + 1].split(":", 1)[0]
    cookie_ok = None            # True=ログイン情報あり / False=無し / None=点検対象外
    if b in _CHROMIUM_DIRS_MAC and sys.platform == "darwin":
        pin = _COOKIE_PIN_ROOT / b / "Cookies"
        st = None
        if _PINNED_PROFILE.get(b):
            _refresh_cookie_pin(b)             # いまのブラウザの状態で点検する
            st = _cookie_db_stats(pin) if pin.is_file() else None
        # （固定できていない時は、前回の実行の写しが残っていても信用しない）
        if st and st[1] > 0:
            cookie_ok = True
            print(f"  🔎 Cookieを点検: ログイン情報あり（{st[0]}個）→ Cookieは原因ではなさそうです")
        else:
            # 写しにログイン情報が無い／写しが無い → 探し直す
            try:
                new_src = pick_logged_in_profile(b)
            except Exception:
                new_src = None
            _PINNED_PROFILE[b] = new_src
            new_pin = _refresh_cookie_pin(b) if new_src else None
            st2 = _cookie_db_stats(Path(new_pin) / "Cookies") if new_pin else None
            if st2 and st2[1] > 0:
                cookie_ok = True
                for i in range(len(YTDLP_COOKIE_ARGS) - 1):
                    if YTDLP_COOKIE_ARGS[i] == "--cookies-from-browser":
                        YTDLP_COOKIE_ARGS[i + 1] = f"{b}:{new_pin}"
                changed = True
                print(f"  🔎 Cookieを点検: ログイン情報の入ったファイルを見つけ直しました（{st2[0]}個）")
            else:
                cookie_ok = False
                print(f"  🔎 Cookieを点検: {b} に YouTube のログイン情報が見つかりません")
                print(f"     → {b} で youtube.com を開いてログインしてから、もう一度作成してください")
    if cookie_ok is not False:
        # Cookieが正しい（または点検対象外）のに失敗 → yt-dlp の古さを疑う
        #   1) 最新 nightly へ（修正が数時間〜数日で届く）
        #   2) それでもダメ／もう最新 → nightly 自体の不具合を疑い、正式版に切り替える
        if _update_ytdlp_now():
            changed = True
        elif _fallback_to_stable_ytdlp():
            changed = True
    return changed


import time as _sleep_time


def _ytdlp_once(args, **kw):
    """Cookie付き→失敗ならCookie無し、の1往復（従来のytdlp_runの中身）。"""
    global YTDLP_COOKIE_ARGS, _COOKIE_DISABLED
    try:
        _refresh_cookie_args()
    except Exception:
        pass
    r = subprocess.run([_ytdlp_exe(), *YTDLP_COOKIE_ARGS, *args], **kw)
    if r.returncode == 0 or not YTDLP_COOKIE_ARGS:
        return r
    # Cookie付きで失敗 → Cookie無しで1回だけやり直す
    r2 = subprocess.run([_ytdlp_exe(), *args], **kw)
    if r2.returncode == 0 and not _COOKIE_DISABLED:
        _COOKIE_DISABLED = True
        YTDLP_COOKIE_ARGS = []      # 以降はCookie無しで通す（毎回2回叩かない）
        print("  ⚠️ ブラウザのCookieを読めませんでした → Cookie無しで続行します")
        print("     （YouTubeにボット判定されるようなら、~/.dj_video_maker/config.json を"
              "消して別のブラウザを選び直してください）")
    return r2


_COOKIE_DISABLED = False

def configure_cookies(config):
    """初回のみ: YouTubeにログイン済みのブラウザを聞いて保存する。"""
    if "cookies_browser" in config:
        return cookie_args_from_config(config)
    print("\n🔐 YouTubeのボット判定を回避するため、ログイン済みブラウザのCookieを使います。")
    print("   （そのブラウザでYouTubeにログイン済みである必要があります）")
    found = detect_browsers()
    opts = found + ["none"]
    label = {"chrome":"Google Chrome","brave":"Brave","edge":"Microsoft Edge",
             "firefox":"Firefox","safari":"Safari","none":"使わない（Cookie無しで試す）"}
    for i, b in enumerate(opts, 1):
        rec = " ← おすすめ" if b == "chrome" else ""
        print(f"   {i}. {label.get(b,b)}{rec}")
    sel = input("  どのブラウザでYouTubeにログインしてますか？ 番号でEnter [Enter→1]: ").strip()
    idx = (int(sel) - 1) if (sel.isdigit() and 1 <= int(sel) <= len(opts)) else 0
    config["cookies_browser"] = opts[idx]
    save_config(config)
    print(f"  ✅ {label.get(opts[idx], opts[idx])} を使います（次回から自動・変更は ~/.dj_video_maker/config.json を削除）")
    return cookie_args_from_config(config)


def run(cmd, capture=True):
    r = subprocess.run(cmd, capture_output=capture, text=capture, errors="replace")
    if r.returncode != 0:
        err = r.stderr if capture else ''
        print(f"\n❌ 失敗: {' '.join(map(str,cmd))}\n{err}")
        sys.exit(1)
    return r

def get_duration(path):
    """コンテナ→ストリームの順で長さ取得。N/A対応。"""
    r = subprocess.run(["ffprobe","-v","quiet","-show_entries","format=duration",
             "-of","default=noprint_wrappers=1:nokey=1",str(path)],
             capture_output=True, text=True, errors="replace")
    val = r.stdout.strip()
    if val and val != "N/A":
        try: return float(val)
        except ValueError: pass
    # ストリーム側から取得を試みる
    r = subprocess.run(["ffprobe","-v","quiet","-show_entries","stream=duration",
             "-of","default=noprint_wrappers=1:nokey=1",str(path)],
             capture_output=True, text=True, errors="replace")
    for line in r.stdout.strip().splitlines():
        if line and line != "N/A":
            try: return float(line)
            except ValueError: continue
    # 最終手段: デコードして測る
    d = _decode_duration(path)
    if d > 0:
        return d
    print(f"\n❌ ファイルの長さを取得できません: {path}")
    sys.exit(1)

def _decode_duration(path):
    """実測で長さを求める（VBR MP3のヘッダ詐称対策）。
    まず全パケットをdemuxし『最後のパケットのPTS+尺』を終端とする。
    ffmpegの -progress out_time_us は最後のパケットの“開始”PTSを報告する
    バージョン（6.x系）があり、音声が末尾1パケット分（数十ms）短く測られて
    映像フレーム予算が音声より1枚不足する。パケット走査はこの差が出ない。"""
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0",
         str(path)],
        capture_output=True, text=True, errors="replace")
    best = 0.0
    if r.returncode == 0:
        for line in r.stdout.splitlines():
            parts = line.strip().split(",")
            if len(parts) < 2:
                continue
            try:
                pts = float(parts[0])
                dur = float(parts[1]) if parts[1] not in ("N/A", "") else 0.0
            except ValueError:
                continue
            if np.isfinite(pts):
                best = max(best, pts + max(0.0, dur))
    if best > 0.5:
        return best
    # パケット走査が使えない形式は従来の実デコード進捗で測る
    r = subprocess.run(
        ["ffmpeg","-nostats","-i",str(path),"-f","null","-progress","pipe:1","-"],
        capture_output=True, text=True, errors="replace")
    last_us = 0
    for line in r.stdout.splitlines():
        if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
            try:
                last_us = max(last_us, int(line.split("=")[1]))
            except ValueError:
                pass
    return last_us / 1_000_000

def get_audio_duration_accurate(path):
    """実際にデコードして正確な長さを測る（VBR MP3のヘッダ詐称対策）"""
    d = _decode_duration(path)
    if d > 0.5:
        return d
    # デコード測定が失敗したらコンテナ情報にフォールバック
    return get_duration(path)

def has_audio(path):
    r = subprocess.run(
        ["ffprobe","-v","quiet","-show_streams","-select_streams","a",
         "-of","default=noprint_wrappers=1:nokey=1",str(path)],
        capture_output=True, text=True, errors="replace")
    return bool(r.stdout.strip())

def get_metadata(music_path):
    r = subprocess.run(
        ["ffprobe","-v","quiet","-show_entries",
         "format_tags=title,artist,album_artist",
         "-of","default=noprint_wrappers=1",str(music_path)],
        capture_output=True, text=True, errors="replace")
    tags = {}
    for line in r.stdout.strip().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            tags[k.lower().replace("tag:","").strip()] = v.strip()
    # 空白だけの無意味なタグ値は空にする（後段でファイル名にフォールバック）
    for k in list(tags.keys()):
        if not tags[k].strip():
            tags[k] = ""
    return tags

MASHUP_SYMBOLS = ["❌","✘","✖","×","╳"]

def is_mashup(music_path):
    import re
    tags = get_metadata(music_path)
    title  = tags.get("title", "")
    artist = tags.get("artist", tags.get("album_artist", ""))
    name   = music_path.stem.lower()
    for kw in ["mashup","mash-up","mash up","medley","メドレー","マッシュアップ"]:
        if kw in name or kw in title.lower():
            return True
    # 明確なマッシュアップ区切り記号（❌✘✖×╳）がファイル名/タイトルにある時だけ
    for sym in MASHUP_SYMBOLS:
        if sym in music_path.stem or sym in title:
            return True
    # 独立した "vs" / "VS"（前後がスペースや区切り）= マッシュアップ。
    # Elvis や vsop のような単語内のvsは拾わない。
    for text in [name, title.lower()]:
        if re.search(r"(?:^|[\s\-_．.])vs(?:[\s\-_．.]|$)", text):
            return True
    # "-to-"（ハイフン挟み）= マッシュアップ。例: SongA-to-SongB
    for text in [name, title.lower()]:
        if "-to-" in text:
            return True
    return False

def parse_mashup_songs(music_path):
    """ファイル名/タイトルから曲名リストを抽出（x や ❌ で分割）"""
    tags = get_metadata(music_path)
    text = tags.get("title", "") or music_path.stem

    # (Mashup)などの表記を除去
    text = re.sub(r'[\(\[\{].*?(mashup|mash-up|mash up|medley).*?[\)\]\}]', '', text, flags=re.I)
    text = re.sub(r'(mashup|mash-up|mash up|medley)', '', text, flags=re.I)

    # アンダースコア→スペース（先に変換して _x_ も分割可能に）
    text = text.replace("_", " ")
    # 区切り文字で分割: ❌ ✘ × x X vs VS
    for sym in MASHUP_SYMBOLS:
        text = text.replace(sym, "|")
    # " x " 単語境界のxのみ（曲名のxを壊さないように前後スペース必須）
    text = re.sub(r'\s+[xX]\s+', '|', text)
    text = re.sub(r'\s+vs\.?\s+', '|', text, flags=re.I)
    text = text.replace("-to-", "|")

    songs = [s.strip(" -_") for s in text.split("|")]
    songs = [s for s in songs if len(s) >= 2]
    return songs

REMIX_PATTERNS = [
    # カッコ内のremix系表記: (xxx Remix) [Club Mix] <HMC Bootleg> など（< >も対象）
    r'[\(\[\{<][^\)\]\}>]*(remix|bootleg|edit|extended|club mix|vip|flip|rework|refix|mix|version|ver\.|ver)[^\)\]\}>]*[\)\]\}>]',
    # カッコ無しの末尾表記: - xxx Remix など
    r'[-–—]\s*[^-–—]*(remix|bootleg|edit|extended mix|club mix|vip|flip|rework|refix)\s*$',
    # その他のノイズ表記（< >も対象）
    r'[\(\[\{<][^\)\]\}>]*(sped up|slowed|nightcore|bass boosted|8d audio|tiktok|lyrics|audio|hq|hd|2019|2020|2021|2022|2023|2024|2025|hmc)[^\)\]\}>]*[\)\]\}>]',
]

def clean_song_query(text):
    """Remix系の表記を取り除いて原曲名にする"""
    cleaned = text
    for pat in REMIX_PATTERNS:
        cleaned = re.sub(pat, '', cleaned, flags=re.I)
    # 残った < > [ ] 内も中身ごと除去（年号やレーベル名などのノイズ）
    cleaned = re.sub(r'[<\[\(\{][^>\]\)\}]*[>\]\)\}]', ' ', cleaned)
    # 単独の remix/bootleg などの単語も除去
    cleaned = re.sub(r'\b(remix|bootleg|rework|refix|flip|edit|extended|vip)\b', '', cleaned, flags=re.I)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip(' -–—_')
    return cleaned if len(cleaned) >= 2 else text

def extract_core_title(artist, title, full_name):
    """
    検索の核となる「アーティスト名 + 原曲名」を抽出する。
    マッシュアップ/ブートレグの長い表記（A VS. B & C - 曲名 <Label Bootleg>）から
    実際の曲名部分だけを取り出す。
    戻り値: (core_artist, core_song)
    """
    raw = title if (title and title.strip()) else full_name
    # まず Remix/Bootleg 表記と括弧ノイズを全部除去（★等の記号もstrip_filename_noiseで除去）
    s = clean_song_query(strip_filename_noise(raw))
    # artistにも装飾記号が入りうるので除去
    if artist:
        artist = re.sub(r'[★☆◎●○■□▲▼◆◇♪♫➤➡⇒※\u2600-\u27BF\U0001F000-\U0001FAFF【】「」『』〈〉《》〔〕]', ' ', artist)
        artist = re.sub(r'\s+', ' ', artist).strip()
    # "ARTIST VS. ARTIST - SONG" や "ARTIST - SONG" の形なら、最後の " - " 以降が曲名
    core_song = s
    core_artist = artist
    if " - " in s or " – " in s:
        parts = re.split(r'\s[-–]\s', s)
        # 一番最後のパートを曲名候補に（複数アーティスト名の後ろが曲名のことが多い）
        core_song = parts[-1].strip()
        # 前半にアーティスト情報があれば、VS等を除いた先頭1組だけ使う
        head = parts[0].strip()
        head = re.split(r'\s+(?:vs\.?|x|×|&|feat\.?|ft\.?)\s+', head, flags=re.I)[0].strip()
        if not core_artist and head and len(head) < 30:
            core_artist = head
    # アーティスト名にVS/&/カンマ/feat等が入ってたら先頭1組だけ
    # （例: "Lady Gaga, Ellison Hard" → "Lady Gaga"。リミキサー名を検索から除く）
    if core_artist:
        core_artist = re.split(r'\s*(?:,|/|;|\bvs\.?\b|\bx\b|×|&|\bfeat\.?\b|\bft\.?\b|\bwith\b)\s*',
                               core_artist, flags=re.I)[0].strip()
    # ファイル名が「曲名 - アーティスト」で、歌手名タグと最後のパートが同じなら、前半が曲名
    if (" - " in s or " – " in s) and artist:
        _parts = re.split(r'\s[-–]\s', s)
        if len(_parts) >= 2 and _compact(_parts[-1]) == _compact(artist):
            core_song = _parts[0].strip()
    # ★2026-12-18 DJ用ファイル名の末尾のBPM（例「Bang Bang (Dirty Intro) 90」）を外す。
    #   残すと曲名「Bang Bang 90」でタイトル照合が全滅し、再生数だけで
    #   別人の「Tracy Chapman - Bang Bang Bang」を掴んでいた。
    _m = re.match(r'^(.*\S)\s+(\d{2,3})$', core_song.strip())
    if _m and 60 <= int(_m.group(2)) <= 200 and len(_m.group(1).strip()) >= 2:
        core_song = _m.group(1)
    return core_artist, core_song.strip()

def strip_filename_noise(text):
    """
    ファイル名特有のノイズを除去して、検索しやすい曲名にする。
    - 先頭のトラック番号: "1-01 ", "01. ", "03_", "12 - " など
    - 拡張子・余計な記号
    - [ ] ( ) 内のタグ的表記（feat.除く）
    """
    t = text
    # 装飾記号を除去（★☆ などファイル整理用の印、絵文字、各種括弧記号）
    t = re.sub(r'[★☆◎●○■□▲▼◆◇♪♫➤➡⇒※\u2600-\u27BF\U0001F000-\U0001FAFF]', ' ', t)
    t = re.sub(r'[【】「」『』〈〉《》〔〕]', ' ', t)
    # 先頭トラック番号（ディスク-トラック / 番号. / 番号- / 番号_ / 番号空白）
    t = re.sub(r'^\s*\d{1,2}[-_.\s]\d{1,2}[\s_.\-]+', '', t)   # 1-01
    t = re.sub(r'^\s*\d{1,3}[\s_.\-]+', '', t)                  # 01. / 03_ / 12 -
    # 末尾/中間の括弧タグ（Audio, HD, MV, Lyric等）— feat系は残す
    def _strip_bracket(m):
        inside = m.group(1).lower()
        if any(k in inside for k in ["feat", "ft.", " featuring"]):
            return m.group(0)
        return ' '
    t = re.sub(r'[\(\[\{]([^\)\]\}]*)[\)\]\}]', _strip_bracket, t)
    # 区切り記号やアンダースコアを空白に
    t = t.replace("_", " ")
    t = re.sub(r'\s+', ' ', t).strip(' -–—_.')
    return t if len(t) >= 2 else text

def title_match_score(query, result_title):
    """検索クエリと結果タイトルの単語一致率（0〜1）"""
    stop = {"official","music","video","mv","the","a","an","of","feat","ft",
            "audio","lyric","lyrics","hd","hq","full","version","ver"}
    q_words = set(w.lower() for w in re.findall(r"[\w']+", query) if len(w) > 1) - stop
    t_words = set(w.lower() for w in re.findall(r"[\w']+", result_title) if len(w) > 1)
    if not q_words: return 0.0
    return len(q_words & t_words) / len(q_words)

def _compact(s):
    """記号と空白を除いて圧縮（"UCHIDA 1" と "UCHIDA1" を同一視するため）。
    ★2026-12-18 以前は英数字以外を全部消していたので、「告白」のような日本語の
      曲名は空文字になり、「タイトルに曲名が入っているか」の確認が素通りだった。
      文字はどの言語でも残す（記号・空白・アンダースコアだけ消す）。"""
    # ★macOS のファイル名は濁点が分かれた形（NFD:「ひ」+「゛」）で来る。YouTube の
    #   タイトル（NFC:「び」）と比べる前に必ず揃える（揃えないと「結び」が一致しない）。
    import unicodedata as _ud
    return re.sub(r'[\W_]+', '', _ud.normalize("NFKC", s or "").lower())


def _name_usable(c):
    """圧縮した名前が照合に使える長さか（英数字は3文字以上、日本語等は2文字以上）"""
    if not c:
        return False
    return len(c) >= (3 if c.isascii() else 2)

# 「別バージョン」を示す語（=自分の曲でなければ原曲MVを優先するため減点する）
OTHER_VERSION_MARKERS = (
    "remix","rmx","bootleg","rework","refix","flip","vip","mashup","mash-up",
    "nightcore","slowed","sped up","spedup","8d","instrumental","karaoke",
    "cover","visualizer","reverb",
    # 音を改変した再アップ（波形が一致しない＝避ける）
    "重低音","重低音強化","bass boost","bassboost","bass boosted","低音強化",
)

# ライブ/アコースティック等の"実演"動画：別歌唱・観客カットで口パク同期に不向き。
# 公式アップでも本物MVより必ず下げる（"Official Live"対策）。語境界で誤爆回避（alive/deliver等）。
PERFORMANCE_RE = re.compile(r"\b(live|acoustic|unplugged|in concert|concert|tour|first take)\b", re.I)

# MV選定：タイトル妥当性のしきい値＆「本物MV」とみなす最低再生数
MV_TIER_MIN = 0.6          # この一致以上の候補は「タイトル妥当」→その中で再生数最多を本物MVとする
MV_MIN_TRUST_VIEWS = 50000 # 早期確定の再生数しきい値。これ未満は再アップ/偽公式疑い→他クエリも探す

# リップシンク前にMVをテンポ補正する最低条件（一直線度）。
#   「等倍より明確に良い倍率」だけでは、無関係な別曲でもたまたま
#   等倍0%・別倍率14%のような差が出て、誤った倍率で伸縮してしまう。
#   最低限これだけは一直線に並んでいること、を条件に加える。
#   （構成を並べ替えたRemixは7〜8%程度、実際にテンポ違いの同一曲は
#     28%以上出るので、その間に線を引く）
TEMPO_ADJUST_MIN_LOCK = 0.20

# 自動選択時、掴んだ候補が「本当にこの曲か」を波形で最終確認する。
#   タイトル一致＋再生数だけだと別曲（例:「Ayo」→再生数の多い「Loyal」）を
#   掴むことがあるため、候補音声をオンセット波形照合して一致しなければ次候補へ回す。
#   複数候補がある自動選択時のみ作動。URL直接指定時は確認しない（ユーザー指定を尊重）。
_AUTO_VERIFY_CANDIDATES = True

# smart_search_mv の結果で「曲名入りのタイトルが1つも無かった」か（choose_video が見る）
_LAST_SEARCH_NAME_MISSING = False

def smart_search_mv(full_name, n=5, artist="", title=""):
    """
    複数の検索パターンを順に試し、タイトル一致率が最も高い結果を採用する。
    Remix/Bootlegの長い表記からは核心の曲名を抽出して検索する。
    戻り値: (results, used_query, used_remix_mv)
    """
    clean_title = strip_filename_noise(title) if (title and title.strip()) else ""
    clean_full  = strip_filename_noise(full_name)
    cleaned_orig = clean_song_query(clean_full)
    is_remix = (cleaned_orig != clean_full)

    # 核心の「アーティスト + 原曲名」を抽出（VS/Bootleg/年号などを除去）
    core_artist, core_song = extract_core_title(artist, title, full_name)

    # 試す検索クエリ（核心曲名を最優先）
    queries = []
    if core_song:
        if core_artist:
            queries.append(f"{core_artist} {core_song} official music video")
            queries.append(f"{core_artist} {core_song}")
        queries.append(f"{core_song} official music video")
        queries.append(f"{core_song}")
    # 補助: タグの曲名
    if clean_title and clean_title != core_song:
        queries.append(f"{clean_title}")
    # 最後の手段: 原曲名（Remix除去版）
    if cleaned_orig and cleaned_orig != core_song:
        queries.append(f"{cleaned_orig}")

    seen = set(); uniq = []
    for q in queries:
        q = q.strip()
        if q and q.lower() not in seen:
            seen.add(q.lower()); uniq.append(q)

    # 一致判定の基準 = 核心曲名（これと一致しない結果は信用しない）
    match_ref = f"{core_artist} {core_song}".strip() if core_song else clean_full

    # 候補スコア: 核心一致 + 公式加点 − 別バージョン(他人のRemix/cover/live等)減点。
    #   ・ユーザーの“その曲の正確なRemix”MVが見つかればそれを最優先（+1.0）
    #   ・それ以外は「原曲MV（別バージョン語を含まない）」を優先する
    _cs = _compact(core_song) if core_song else ""
    _ca = _compact(core_artist) if core_artist else ""
    # タグに曲名がある＝「どちらが曲名か」が分かっている。ファイル名だけの時は
    # 「アーティスト - 曲名」か「曲名 - アーティスト」か分からない。
    _order_known = bool(title and title.strip())
    def _name_variants(name):
        # 「Watson, Jin Dogg, ANARCHY」→ ["watsonjindogganarchy", "watson"]
        if not name:
            return []
        first = re.split(r'\s*(?:,|/|;|\bvs\.?\b|\bx\b|×|&|\bfeat\.?\b|\bft\.?\b|\bwith\b)\s*',
                         name, flags=re.I)[0]
        out = []
        for v in (_compact(name), _compact(first)):
            if v and v not in out:
                out.append(v)
        return out
    _csv = _name_variants(core_song)
    _cav = _name_variants(core_artist)
    global _LAST_SEARCH_NAME_MISSING
    _LAST_SEARCH_NAME_MISSING = False
    def cand_score(t):
        base = title_match_score(match_ref, t)
        # スペース/桁つき表記の揺れ対策（"UCHIDA 1" ⇔ "UCHIDA1"）
        if _name_usable(_cs) and _cs in _compact(t):
            base = max(base, 0.7)
        # ユーザーが指定した、その曲の正確なRemixのMVなら最優先
        if is_remix and title_match_score(clean_full, t) >= 0.6:
            return base + 1.0
        tl = t.lower()
        score = base
        is_official = any(k in tl for k in ("official", "music video", "official video", "公式"))
        if is_official:
            score += 0.4   # 公式アップを強く優先（重低音再アップ/海外ファン動画より上）
        # 実演動画（ライブ/アコースティック等）は別歌唱・観客カットで口パク不可。
        #   公式でも本物MVより必ず下げる（"Official Live" を主候補にしない）。
        if PERFORMANCE_RE.search(t):
            score -= 0.6
        # 別バージョン/リリック/Visualizer減点。ただし公式アップなら本物なので軽くする
        #   （例: "Our Style (Official Visualizer 歌詞付き)" は公式＝沈めない）
        if any(mk in tl for mk in OTHER_VERSION_MARKERS):
            score -= 0.15 if is_official else 0.5
        # 海外ファンの歌詞/翻訳re-up（テキスト被せ・本物でない）を減点
        if any(fk in tl for fk in ("가사", "번역", "한국어", "translation", "traducc",
                                   "traduç", "vietsub", "subtitulado", "letra", "แปล")):
            score -= 0.5
        return score

    # --- 候補をクエリ横断でプールし、「タイトル妥当な中で再生数最多」を本物MVとして選ぶ ---
    #   official/music video をタイトルに詰めただけの低再生“偽公式”を、再生回数で見抜く。
    def _is_exact_remix(t):
        return is_remix and title_match_score(clean_full, t) >= 0.6

    _LAST_SEARCH_NAME_MISSING_LOCAL = [False]
    def _pick(items):
        cands = list(items)
        _LAST_SEARCH_NAME_MISSING_LOCAL[0] = False
        if not cands:
            return [], -1.0
        # 1) ユーザー指定の正確なRemix MVが居れば最優先（再生数より上）
        exact = [r for r in cands if _is_exact_remix(r["title"])]
        if exact:
            exact.sort(key=lambda r: (cand_score(r["title"]), r.get("views", 0)), reverse=True)
            return exact, cand_score(exact[0]["title"])
        # 2) タイトルが十分妥当な候補の中で「再生回数が最多」＝本物の公式MV
        #    （詐称タイトルの低再生アップを、ここで再生数によって弾く）
        #    ★ただし曲名がタイトルに入っていることを必須にする。これが無いと
        #      「Ayo」を探して、同じアーティストで再生数が桁違いに多い別曲
        #      「Loyal」を再生数だけで掴んでしまう（実際に起きた）。
        #      曲名(_cs)が3文字以上あるなら、タイトルに曲名を含む候補だけを
        #      再生数勝負に参加させる。含む候補が無ければ従来どおり全候補で妥協。
        # ★2026-12-18 曲名と歌手名の「両方」がタイトルに入っている候補を最優先。
        #   ファイル名が「曲名 - アーティスト」の時に、ツールは「アーティスト - 曲名」と
        #   読んでしまい、歌手名を曲名として照合していた。その歌手の動画は全部
        #   「曲名を含む」扱いになり、再生数の多い別曲を掴んだ
        #   （実例: 告白 - Ayumu Imazu → 「結び」、KATTARINA - LANA → 「TURN IT UP」）。
        #   両方を含む候補なら、どちらが曲名でも正しい。
        def _has(r, c):
            # c は名前の候補リスト（全体／先頭の1人だけ）。どれか1つでもタイトルに入っていれば可
            t = _compact(r["title"])
            return any(_name_usable(x) and x in t for x in (c if isinstance(c, list) else [c]))
        both = [r for r in cands if _has(r, _csv) and _has(r, _cav)]
        named = []
        if both:
            named = both
        elif _order_known:
            named = [r for r in cands if _has(r, _csv)]
        else:
            # どちらが曲名か分からない → 候補タイトルに「出てくる数が少ない方」を曲名とみなす
            # （歌手名はその人の動画すべてに出るが、曲名はその曲の動画にしか出ない）
            halves = [c for c in (_csv, _cav) if any(_name_usable(x) for x in c)]
            if halves:
                rare = min(halves, key=lambda c: sum(1 for r in cands if _has(r, c)))
                named = [r for r in cands if _has(r, rare)]
        if named:
            good = [r for r in named if cand_score(r["title"]) >= MV_TIER_MIN] or named
            good.sort(key=lambda r: (r.get("views", 0), cand_score(r["title"])), reverse=True)
            return good, cand_score(good[0]["title"])
        # 曲名入りの候補が1つも無い＝別の曲を掴む恐れが高い（呼び出し側で警告/スキップ）
        _LAST_SEARCH_NAME_MISSING_LOCAL[0] = bool(
            any(_name_usable(x) for x in _csv) if _order_known
            else any(_name_usable(x) for x in _csv + _cav))
        plausible = [r for r in cands if cand_score(r["title"]) >= MV_TIER_MIN]
        if plausible:
            plausible.sort(key=lambda r: (r.get("views", 0), cand_score(r["title"])), reverse=True)
            return plausible, cand_score(plausible[0]["title"])
        # 3) 妥当な一致が無い → スコア最良で妥協
        cands.sort(key=lambda r: (cand_score(r["title"]), r.get("views", 0)), reverse=True)
        return cands, cand_score(cands[0]["title"])

    pool = {}
    best = None; best_query = uniq[0] if uniq else full_name
    for q in uniq[:6]:
        results = search_youtube_mv(q, n)
        if not results:
            continue
        for r in results:
            rid = r.get("id")
            if rid and rid not in pool:
                r["_q"] = q; pool[rid] = r
        picked, top_score = _pick(pool.values())
        if picked:
            best = picked; best_query = picked[0].get("_q", q)
            top_title = picked[0]["title"]
            # 早期確定：実演でなく、かつ「正確Remix or 十分な再生がある本物MV」が見つかったら打ち切り。
            #   低再生（偽公式の疑い）の時は止まらず、他クエリで本物を探し続ける。
            if top_score >= 0.6 and not PERFORMANCE_RE.search(top_title) and \
               (_is_exact_remix(top_title) or picked[0].get("views", 0) >= MV_MIN_TRUST_VIEWS):
                break

    # 一致率が低すぎる(誤検索)場合は、核心曲名そのものを最終クエリにして再検索
    top_now = cand_score(best[0]["title"]) if best else -1.0
    if best is None or top_now < 0.34:
        fallback_q = core_song if core_song else clean_full
        results = search_youtube_mv(fallback_q, n)
        if results:
            for r in results:
                rid = r.get("id")
                if rid and rid not in pool:
                    r["_q"] = fallback_q; pool[rid] = r
            best, _ = _pick(pool.values())
            if best:
                best_query = best[0].get("_q", fallback_q)

    if best is None:
        return [], best_query, False
    _LAST_SEARCH_NAME_MISSING = bool(_LAST_SEARCH_NAME_MISSING_LOCAL[0])
    used_remix = is_remix and (title_match_score(clean_full, best[0]["title"]) >= 0.6)
    return best, best_query, used_remix

def search_youtube_mv(query, n=3):
    # リリック動画を除外すると件数が減るので、多め(n+3)に取得してから絞る
    fetch_n = n + 3
    r = ytdlp_run([
        f"ytsearch{fetch_n}:{query}",
        "--no-playlist",
        "--print", "%(title)s\t%(id)s\t%(duration)s\t%(view_count)s",
        "--no-download"
    ], capture_output=True, text=True, errors="replace")
    results = []
    lyric_results = []
    for line in r.stdout.strip().splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            t = parts[0]
            tl = t.lower()
            try:
                vc = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0
            except Exception:
                vc = 0
            item = {"title": t, "id": parts[1],
                    "duration": parts[2] if len(parts) > 2 else "?",
                    "views": vc}
            # リリック/歌詞付きは原則後回し（口パク不可）。ただし公式アップ
            # （"Official Visualizer 歌詞付き" 等）は本物なので主候補に残す。
            is_off = any(k in tl for k in ("official", "公式"))
            if (not is_off) and any(kw in tl for kw in ("lyric", "lyrics", "歌詞", "lyric video", "with lyrics")):
                lyric_results.append(item)
                continue
            results.append(item)
    # 非リリック候補が足りなければ、リリック/Visualizerも候補に足す（公式がそれだけの曲対策）
    if len(results) < n:
        results += lyric_results
    return results[:n]

def normalize_youtube_url(url):
    """YouTube URLから動画IDだけを抽出し、クリーンな単一動画URLに正規化する。
    再生リスト(list=)・時刻(t=)・その他の余計なパラメータを全て除去して、
    「その1本だけ」を確実にダウンロードできるようにする。
    抽出できなければ None。"""
    import re as _re
    url = (url or "").strip()
    vid = None
    m = _re.search(r'youtu\.be/([A-Za-z0-9_-]{11})', url)
    if m: vid = m.group(1)
    if not vid:
        m = _re.search(r'[?&]v=([A-Za-z0-9_-]{11})', url)
        if m: vid = m.group(1)
    if not vid:
        m = _re.search(r'/(?:shorts|embed|live|v)/([A-Za-z0-9_-]{11})', url)
        if m: vid = m.group(1)
    return f"https://www.youtube.com/watch?v={vid}" if vid else None


def choose_video(music_path):
    """YouTube候補から動画を選んでURLを返す。Remixは候補選択を省いて自動採用。"""
    tags = get_metadata(music_path)
    title  = tags.get("title", "")
    artist = tags.get("artist", tags.get("album_artist", ""))

    # ---- URLモード（DJVM_MANUAL_URL=1 で起動時）: 検索せずURLを直接貼ってもらう ----
    if os.environ.get("DJVM_MANUAL_URL", "0") == "1":
        _disp = f"{artist} - {title}".strip(" -") or music_path.stem
        print(f"\n  🎵 曲: {_disp}")
        while True:
            u = input("  📋 この曲に使うYouTubeのURLを貼り付けてください:\n  > ").strip()
            clean = normalize_youtube_url(u)
            if clean:
                if clean != u:
                    print(f"  ✓ この動画に確定します（再生リスト等は無視）: {clean}")
                return [clean]
            print("  ⚠️ YouTubeのURLではないようです（https://www.youtube.com/watch?v=... の形で貼ってください）")
    if title and title.strip():
        # タイトルタグがある → アーティスト + タイトル
        full_name = f"{artist} {title}".strip()
        print(f"\n  🎵 曲情報: {artist} - {title}")
    elif artist and artist.strip():
        # タイトルが無い → アーティスト + ファイル名（ファイル名が曲名のことが多い）
        full_name = f"{artist} {music_path.stem}".strip()
        print(f"\n  🎵 曲情報: {artist} - {strip_filename_noise(music_path.stem)}")
        # 以降の曲名抽出でもファイル名を使えるよう title にファイル名を入れる
        title = music_path.stem
    else:
        full_name = music_path.stem
        print(f"\n  🎵 ファイル名から検索: {strip_filename_noise(full_name)}")

    # Remix/Bootlegかどうか（候補を聞かず自動採用するかの判定にのみ使う）
    _raw_for_remix = (title or full_name)
    _cleaned_for_remix = clean_song_query(_raw_for_remix)
    is_remix = (_cleaned_for_remix != _raw_for_remix)

    print(f"  🔍 YouTube検索中...")
    results, used_query, used_remix = smart_search_mv(full_name, 5, artist=artist, title=title)
    print(f"     検索ワード: {used_query}")
    if not results:
        print("  ❌ MVが見つかりませんでした")
        if os.environ.get("DJVM_WEB") == "1":
            # Web版：手入力できないので、この曲は諦めて次へ（全体は止めない）
            print("     → この曲はスキップします。URL欄にYouTubeのURLを貼ると確実に作れます。")
            raise RuntimeError("MVが見つかりませんでした（URL欄にURLを貼ると確実です）")
        try:
            u = input("  URLを手動入力:\n  > ").strip()
        except EOFError:
            u = ""
        if not u:
            raise RuntimeError("MVが見つかりませんでした")
        return [u]

    def _url(r): return f"https://www.youtube.com/watch?v={r['id']}"
    all_urls = [_url(r) for r in results]   # best-first（静止画なら順に次を試す）

    # ★2026-12-18 曲名がタイトルに入った動画が1つも見つからない時は、
    #   再生数だけで「同じ歌手の別の曲」を掴んで作ってしまうより、はっきり知らせる。
    #   ファイル名だけ（タグなし）で曲名と歌手名の順番も分からない時は、Web版では
    #   この曲をスキップする（間違ったMVで黙って完成させない）。
    if _LAST_SEARCH_NAME_MISSING:
        print(f"  ⚠️ 曲名がタイトルに入ったMVが見つかりません（いちばん近い候補: {results[0]['title']}）")
        if os.environ.get("DJVM_WEB") == "1" and not (title and title.strip() and artist):
            print("     → 別の曲のMVで作ってしまうのを防ぐため、この曲はスキップします。"
                  "URL欄にYouTubeのURLを貼ると確実に作れます。")
            raise RuntimeError("曲名が一致するMVが見つかりませんでした（URL欄にURLを貼ると確実です）")
        print("     → 別の曲の可能性があります。違っていたら URL欄 にMVのURLを貼って作り直してください。")

    # Edit/Remixも自動で上位候補を採用（Enter不要）。候補は表示だけする。
    if is_remix:
        _v = results[0].get("views", 0)
        _vtxt = f"（再生{_v:,}回）" if _v else ""
        print(f"  ✅ 自動候補: {results[0]['title']} {_vtxt}")
        if _v and _v < 50000:
            print("  ⚠️ 再生回数が少なめです（本物の公式MVでない可能性）。")
        return all_urls

    # 通常曲も自動で上位候補を採用（Enter不要）。
    print(f"  ✅ 自動選択: {results[0]['title']} ({results[0]['duration']}秒)")
    return all_urls

def extract_mono_wav(src, dst, sr=11025, duration=None):
    cmd = ["ffmpeg","-y","-i",str(src)]
    if duration: cmd += ["-t",str(duration)]
    cmd += ["-ar",str(sr),"-ac","1","-f","wav",str(dst)]
    run(cmd)

_PHASE_NOTED = set()

def wav_to_array_path(path, sr=11025, duration=None):
    """音声を解析用のモノラル配列にする。
    ★2026-12-18 左右の片方が逆位相（波形が上下反転）の音源に対応。
      普通に左右を足すと、真ん中の音（ボーカル・ベース・キック）が打ち消し合って
      消え、同じ録音どうしでも波形・メロディ・テンポが全部外れる
      （実例の疑い: Money Money の公式MV。同じ版なのに波形p80=0.12・一直線度6%）。
      左右の相関が強くマイナスなら、片方を反転してから足す。普通の曲は従来どおり。"""
    cmd = ["ffmpeg","-y","-i",str(path)]
    if duration: cmd += ["-t",str(duration)]
    cmd += ["-f","s16le","-ac","2","-ar",str(sr),"-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    st = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if st.size < 4:
        return st
    st = st[: (st.size // 2) * 2].reshape(-1, 2)
    L, R = st[:, 0], st[:, 1]
    try:
        n = min(len(L), sr * 120)
        a, b = L[:n] - L[:n].mean(), R[:n] - R[:n].mean()
        den = float(np.sqrt((a * a).sum() * (b * b).sum())) + 1e-12
        corr = float((a * b).sum()) / den
    except Exception:
        corr = 0.0
    if corr < -0.30:
        key = str(path)
        if key not in _PHASE_NOTED:
            _PHASE_NOTED.add(key)
            print(f"     🔀 {Path(str(path)).name}: 左右の片方が逆位相（相関{corr:.2f}）→ 反転を戻して解析します")
        return ((L - R) * 0.5).astype(np.float32)
    return ((L + R) * 0.5).astype(np.float32)

# ============================================================
# オフセット検出（3手法）
# ============================================================

HOP = 512

# 全セグメント共通の映像規格（これを揃えないと結合時にズレる）
VF_NORM = "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=30,setsar=1"
ENC_ARGS = ["-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p","-video_track_timescale","15360"]

def compute_features(audio, sr=11025, hop=HOP):
    """オンセットエンベロープ + クロマグラム（12次元）"""
    nperseg = 2048
    f, t, Z = stft(audio, fs=sr, nperseg=nperseg, noverlap=nperseg-hop)
    mag = np.abs(Z)
    fps = sr / hop

    log_mag = np.log1p(mag * 100)
    flux = np.diff(log_mag, axis=1, prepend=log_mag[:, :1])
    onset = np.maximum(flux, 0).sum(axis=0)
    if onset.std() > 0:
        onset = (onset - onset.mean()) / onset.std()

    chroma = np.zeros((12, mag.shape[1]))
    for i, freq in enumerate(f):
        if freq < 60 or freq > 4000: continue
        midi = 69 + 12 * np.log2(freq / 440.0)
        chroma[int(round(midi)) % 12] += mag[i]
    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    norms[norms == 0] = 1
    chroma = chroma / norms

    return onset, chroma, fps

def xcorr_norm(a, b):
    c = correlate(a, b, mode='full', method='fft')
    denom = np.sqrt((a**2).sum() * (b**2).sum()) + 1e-9
    return c / denom

def chroma_xcorr(cm, cv):
    """12次元クロマの2D相関（時間軸方向）"""
    total = None
    for b in range(12):
        c = correlate(cm[b], cv[b], mode='full', method='fft')
        total = c if total is None else total + c
    denom = np.sqrt((cm**2).sum() * (cv**2).sum()) + 1e-9
    return total / denom

def verify_alignment(cm, cv, lag_frames):
    """指定ラグで重ねた時の平均コサイン類似度（0〜1）= 検証スコア"""
    if lag_frames >= 0:
        m_seg = cm[:, lag_frames:]
        v_seg = cv
    else:
        m_seg = cm
        v_seg = cv[:, -lag_frames:]
    n = min(m_seg.shape[1], v_seg.shape[1])
    if n < 10: return 0.0
    sims = (m_seg[:, :n] * v_seg[:, :n]).sum(axis=0)
    return float(sims.mean())

def refine_offset_waveform(video_audio, music_audio, coarse_sec, sr=11025, window=1.0):
    """粗いオフセットの±window秒を波形相関で微調整（同一音源時にサンプル精度）"""
    try:
        n_v = min(len(video_audio), sr * 30)
        v = video_audio[:n_v]
        start = int(max(0, (coarse_sec - window) * sr))
        end   = int(min(len(music_audio), (coarse_sec + window) * sr + n_v))
        m = music_audio[start:end]
        if len(m) < n_v: return coarse_sec, 0.0
        c = correlate(m, v, mode='valid', method='fft')
        denom = np.sqrt((m**2).sum() * (v**2).sum()) + 1e-9
        peak = int(np.argmax(c))
        conf = float(c[peak] / denom)
        refined = (start + peak) / sr
        return refined, conf
    except Exception:
        return coarse_sec, 0.0

def find_offset_advanced(video_audio, music_audio, sr=11025):
    """
    改良版検出:
    1. オンセット相関 + クロマ2D相関で複数のラグ候補を生成
    2. 各候補をクロマ重ね合わせで検証し、最良を選ぶ
    3. 波形相関で微調整（同一音源ならサンプル精度に）
    戻り値: (オフセット秒, 検証スコア0-1, 手法名)
    """
    ov, cv, fps = compute_features(video_audio, sr)
    om, cm, _   = compute_features(music_audio, sr)
    nb = len(ov)

    candidates = set()
    c_onset = xcorr_norm(om, ov)
    for idx in np.argsort(c_onset)[-5:]:
        candidates.add(int(idx - (nb - 1)))
    c_chroma = chroma_xcorr(cm, cv)
    for idx in np.argsort(c_chroma)[-5:]:
        candidates.add(int(idx - (nb - 1)))

    best_lag, best_score = 0, -1.0
    for lag in candidates:
        score = verify_alignment(cm, cv, lag)
        if score > best_score:
            best_score, best_lag = score, lag

    coarse_sec = best_lag / fps

    # 波形微調整
    refined_sec, wf_conf = refine_offset_waveform(video_audio, music_audio, coarse_sec, sr)
    if wf_conf > 0.3 and abs(refined_sec - coarse_sec) < 1.5:
        return refined_sec, best_score, "波形精密"
    return coarse_sec, best_score, "クロマ検証"

SEG_WINDOW_SEC = 4.0
SEG_SCORE_TH   = 0.50

def align_segments(video_audio, music_audio, sr=11025, window_sec=SEG_WINDOW_SEC):
    """
    Edit/Remix対応の区間アライメント。
    曲を4秒窓に分割し、各窓がMVのどこに対応するか検索。
    連続する窓をグループ化してセグメントにする。
    戻り値: [(music_start, music_end, mv_start or None), ...]
      mv_start=None はMVに対応箇所なし（フィラー区間）
    """
    ov, cv, fps = compute_features(video_audio, sr)
    om, cm, _   = compute_features(music_audio, sr)
    win = max(8, int(window_sec * fps))
    n_win = max(1, int(np.ceil(cm.shape[1] / win)))

    def verify_at(seg, pos):
        F = seg.shape[1]
        if pos < 0 or pos + F > cv.shape[1]: return -1.0
        return float((cv[:, pos:pos+F] * seg).sum(axis=0).mean())

    def peak_uniqueness(total, pos, exclude):
        # その窓のMV対応が「一意か」を測る。反復曲（YMCA等）は別位置も同じくらい
        # 高く相関する→2位/1位が1に近い→一意性が低い。本物の一致は1位だけ尖る。
        if total.size <= 1:
            return 1.0
        best = float(total[pos])
        if best <= 0:
            return 0.0
        lo = max(0, pos - exclude); hi = min(total.size, pos + exclude + 1)
        masked = total.copy()
        masked[lo:hi] = -np.inf
        m = np.max(masked)
        second = float(m) if np.isfinite(m) else 0.0
        if second <= 0:
            return 1.0
        return max(0.0, 1.0 - second / best)

    # 各窓のMV対応位置を検索（連続性優先 + 平坦度ゲート）
    UNIFORM = 1.0 / np.sqrt(12)  # 完全に平坦なクロマの最大ビン値
    maps = []
    uniq_list = []
    prev_best = None
    for w in range(n_win):
        s = w * win
        e = min(s + win, cm.shape[1])
        seg = cm[:, s:e]
        F = seg.shape[1]
        if F < 8 or cv.shape[1] < F:
            maps.append((None, 0.0)); prev_best = None; continue

        # 平坦度ゲート: 音程的内容がない（ノイズ/無音）窓はフィラーへ
        peakiness = float(seg.max(axis=0).mean())
        if peakiness < UNIFORM * 1.35:
            maps.append((None, 0.0)); prev_best = None; continue

        total = None
        for b in range(12):
            c = correlate(cv[b], seg[b], mode='valid', method='fft')
            total = c if total is None else total + c
        pos = int(np.argmax(total))
        score = verify_at(seg, pos)
        uniq_list.append(peak_uniqueness(total, pos, win))

        # 連続性優先: 前の窓の続き位置でもほぼ同等に合うならジャンプしない
        if prev_best is not None:
            cont_pos = prev_best + win
            cont_score = verify_at(seg, cont_pos)
            if cont_score >= max(SEG_SCORE_TH, score * 0.88):
                pos, score = cont_pos, cont_score

        maps.append((pos, score))
        prev_best = pos if score >= SEG_SCORE_TH else None

    # グループ化: MV位置が連続している窓をまとめる
    tol = int(1.0 * fps)  # 1秒の許容ズレ
    segments = []
    cur_start_w = 0
    cur_mv_pos  = None  # グループ先頭のMVフレーム位置
    prev_pos    = None

    def close_group(end_w):
        nonlocal cur_start_w, cur_mv_pos
        m_start = cur_start_w * win / fps
        m_end   = end_w * win / fps
        mv_s    = (cur_mv_pos / fps) if cur_mv_pos is not None else None
        if m_end > m_start + 0.3:
            segments.append([m_start, m_end, mv_s])
        cur_start_w = end_w

    for w, (pos, score) in enumerate(maps):
        valid = (pos is not None and score >= SEG_SCORE_TH)
        if w == 0:
            cur_mv_pos = pos if valid else None
            prev_pos = pos if valid else None
            continue
        if valid and prev_pos is not None and abs(pos - (prev_pos + win)) <= tol:
            prev_pos = pos  # 連続 → グループ継続
        elif valid and cur_mv_pos is None and prev_pos is None:
            # フィラーから有効区間へ
            close_group(w)
            cur_mv_pos = pos
            prev_pos = pos
        elif valid:
            # ジャンプ（構成の切り替わり）→ グループを閉じて新規開始
            close_group(w)
            cur_mv_pos = pos
            prev_pos = pos
        else:
            # 無効窓
            if cur_mv_pos is not None:
                close_group(w)
                cur_mv_pos = None
            prev_pos = None

    close_group(n_win)

    # 末尾を音楽の実長に合わせる
    music_total = len(music_audio) / sr
    if segments:
        segments[-1][1] = music_total

    # 短すぎるMV区間（<3秒）はフィラー化（チラつき防止）
    for seg in segments:
        if seg[2] is not None and (seg[1] - seg[0]) < 3.0:
            seg[2] = None

    # 隣接フィラーを統合
    merged = []
    for seg in segments:
        if merged and merged[-1][2] is None and seg[2] is None:
            merged[-1][1] = seg[1]
        else:
            merged.append(seg)
    # 有効窓の平均一致スコア（同一音源=高い / 別アレンジRemix=低い）を信頼度として返す
    valid_scores = [sc for (p, sc) in maps if p is not None and sc >= SEG_SCORE_TH]
    avg_score = float(np.mean(valid_scores)) if valid_scores else 0.0
    # 一致の一意性（反復曲=低い）。スコアが高くても一意性が低ければ偽の一致。
    uniqueness = float(np.median(uniq_list)) if uniq_list else 0.0
    return [(s, e, mv) for s, e, mv in merged], avg_score, uniqueness

_CONTENT_ALIGN_SLOPES = {}     # 区間の曲側開始秒 → その区間で実測した MV/曲 の速さ


def _run_slope(run, min_span=20.0):
    """音内容アラインの1ラン（[(曲秒, MV秒, 類似度), ...]）の傾きを外れ値に強く測る。
    戻り: (傾き, 切片) / 測れない時は None。
    20秒以上の広がりと十分な点数が無いランは、1フレーム(約0.09秒)の量子化で
    傾きがぶれるので測らない（None＝従来の扱いに任せる）。"""
    try:
        t = np.array([a[0] for a in run], dtype=float)
        m = np.array([a[1] for a in run], dtype=float)
        if len(t) < 12 or (t.max() - t.min()) < min_span:
            return None
        sl = [(m[j] - m[i]) / (t[j] - t[i])
              for i in range(len(t)) for j in range(i + 1, len(t)) if t[j] - t[i] >= 8.0]
        if len(sl) < 10:
            return None
        k = float(np.median(sl)); c = float(np.median(m - k * t))
        res = np.abs(m - (k * t + c))
        if float(np.mean(res <= 0.35)) < 0.70:       # 直線に乗らないランは信用しない
            return None
        return k, c
    except Exception:
        return None


def content_align_plan(music_audio, video_audio, music_dur, vid_dur, sr=11025,
                       win_sec=4.0, hop_sec=1.0, slope_tol=0.25, min_run=4):
    """音内容アライン（6/24 fix_mv_align 方式）。
    クロマで edit↔MV のアンカー列を作り、slope≈1（1:1で前進）の連続ランだけを本体採用、
    反復で飛んだ窓は捨てる。各ランは中央値オフセットで頑健に配置。先頭の不安定域はイントロ。
    align_segments の窓ごと当て込みと違い『連続して前進している区間』しか使わないので、
    反復曲でもドリフト/末尾巻き戻りが出ない。戻り: seg_plan [(s,e,mv)] または None。"""
    try:
        om, cm, fps = compute_features(music_audio, sr)
        ov, cv, _   = compute_features(video_audio, sr)
    except Exception:
        return None
    W = int(win_sec * fps); step = max(1, int(hop_sec * fps))
    Te, To = cm.shape[1], cv.shape[1]
    if Te < W + step or To < W:
        return None
    anchors = []
    # 各窓のMV側ベスト位置を探す。従来は j を2フレームずつ動かす二重ループで、
    # 曲・MVが長いと数十万回の内積になり重かった（実測 約8秒）。
    # 粗探索を「12バンドそれぞれのFFT相互相関の和」に置き換える。数学的に
    # 内積スキャンと同値だが、O(N log N) で一気に全オフセットを評価でき桁違いに速い。
    # ピーク近傍だけ従来どおり内積で微調整するので、結果（採用位置）は変わらない。
    cv_col_sq = np.sum(cv * cv, axis=0)                # 各MV列のノルム^2
    cv_win_sq = np.convolve(cv_col_sq, np.ones(W), mode="valid")  # 各MV窓のノルム^2
    for s in range(0, max(1, Te - W), step):
        e = cm[:, s:s+W]
        en = e / (np.linalg.norm(e) + 1e-9)
        # 12バンドのFFT相互相関の和 = 窓 en を MV全域に滑らせた内積列（正規化前）
        corr = None
        for b in range(12):
            c = correlate(cv[b], en[b], mode="valid", method="fft")
            corr = c if corr is None else corr + c
        # 有効なオフセット範囲 [0, To-W] に切り出し、窓ノルムで正規化してベスト位置
        valid = corr[:max(1, To - W)]
        denom = np.sqrt(cv_win_sq[:valid.shape[0]]) + 1e-9
        simarr = valid / denom
        bestj = int(np.argmax(simarr))
        best = float(simarr[bestj])
        # ピーク近傍だけ従来の内積で微調整（FFTの丸めやマスク端の補正）
        for j in range(max(0, bestj-2), min(To - W, bestj+3)):
            o = cv[:, j:j+W]
            sim = float(np.sum(en * o)) / (np.linalg.norm(o) + 1e-9)
            if sim > best:
                best, bestj = sim, j
        anchors.append(((s + W//2) / fps, (bestj + W//2) / fps, best))
    if len(anchors) < 2:
        return None
    # slope≈1 の連続ランを抽出
    runs = []; cur = [anchors[0]]
    for prev, a in zip(anchors, anchors[1:]):
        d_e = a[0] - prev[0]; d_m = a[1] - prev[1]
        ok = d_e > 0 and abs(d_m / d_e - 1.0) <= slope_tol
        if ok: cur.append(a)
        else: runs.append(cur); cur = [a]
    runs.append(cur)
    runs = [r for r in runs if len(r) >= min_run]
    if not runs:
        return None
    segs = []
    _CONTENT_ALIGN_SLOPES.clear()
    for r in runs:
        offs = np.array([mv - ed for ed, mv, _ in r])
        offset = float(np.median(offs))                       # 区間内は中央値オフセットで頑健
        e0 = r[0][0]; e1 = r[-1][0] + hop_sec
        m0 = max(0.0, e0 + offset)
        # ★このランの中で、MVが曲に対して何倍の速さで進んでいるかを実測する。
        #   ランの条件は「隣の窓との傾きが1±25%」と緩いので、数%のテンポ差が
        #   あってもランは切れない。逆にテンポが同じなら傾きはぴったり1になる。
        #   これを控えておき、後段の伸縮補正が「測った速さ」を使えるようにする
        #   （詳細は伸縮補正の所の注記。実例: One Night Carnival）。
        _sl = _run_slope(r)
        if _sl is not None:
            _k, _c = _sl
            if abs(_k - 1.0) > 0.004:
                m0 = max(0.0, _k * e0 + _c)                   # 傾きがある時は直線上の位置から始める
            _CONTENT_ALIGN_SLOPES[round(float(e0), 2)] = float(_k)
        segs.append([e0, e1, m0])
    segs.sort(key=lambda s: s[0])
    intro_end = segs[0][0]
    for i in range(len(segs) - 1):
        segs[i][1] = segs[i+1][0]                             # 次の開始まで伸ばす（継ぎ目なめらか）
    segs[-1][1] = music_dur
    plan = []
    if intro_end > 0.3:
        lead = max(0.0, segs[0][2] - intro_end)              # イントロはMVを本体へ繋ぐように流す
        plan.append((0.0, intro_end, lead))
    for e0, e1, m0 in segs:
        plan.append((e0, e1, m0))
    return plan

def robust_linear_offset(music_audio, video_audio, sr=11025, win_sec=4.0, hop_sec=2.0):
    """同テンポ前提で、本編をMVに乗せる単一オフセット d（MV時刻 = 曲時刻 + d）を多数決で求める。
    反復で一部の窓が隣の繰り返しに飛んでも、多数の窓が真の d に集まるので頑健。
    戻り: (d秒, インライア率 0..1)。率が高いほど『同テンポ・並べ替え無し』で信頼できる。"""
    try:
        om, cm, fps = compute_features(music_audio, sr)
        ov, cv, _   = compute_features(video_audio, sr)
    except Exception:
        return 0.0, 0.0
    win = int(win_sec * fps); hop = max(1, int(hop_sec * fps))
    UNIFORM = 1.0 / np.sqrt(12)
    offs = []
    for s in range(0, max(1, cm.shape[1] - win), hop):
        seg = cm[:, s:s+win]
        if seg.shape[1] < win:
            break
        if float(seg.max(axis=0).mean()) < UNIFORM * 1.35:   # 無音/ノイズ窓は無視
            continue
        total = None
        for b in range(12):
            c = correlate(cv[b], seg[b], mode='valid', method='fft')
            total = c if total is None else total + c
        if total is None or total.size == 0:
            continue
        pos = int(np.argmax(total))
        offs.append(pos / fps - s / fps)
    if len(offs) < 4:
        return 0.0, 0.0
    offs = np.array(offs, dtype=np.float64)
    med = np.median(offs)
    inl = offs[np.abs(offs - med) < 1.5]      # 中央値付近に集まる窓＝正しいオフセット
    frac = inl.size / offs.size
    d = float(np.mean(inl)) if inl.size else float(med)
    return d, frac

def _refine_plan_offset_by_onset(seg_plan, music_audio, video_audio, sr=11025, max_shift=4.0):
    """クロマ配置後の“最後修正”。オンセット(拍)で全区間を同じだけ微調整して数秒ズレを詰める。
    拍は別マスター(リミックス)でも共有されるので有効。ズレ≈0なら変化なし。
    戻り: (補正後プラン, delta秒)。"""
    mv_segs = [(s, e, mv) for s, e, mv in seg_plan if mv is not None]
    if not mv_segs:
        return seg_plan, 0.0
    try:
        om, _, fps = compute_features(music_audio, sr)
        ov, _, _   = compute_features(video_audio, sr)
    except Exception:
        return seg_plan, 0.0
    vid_dur = ov.size / fps
    # 最長の有効区間で代表的にオフセットを測る（拍が一番効く）
    s, e, mv = max(mv_segs, key=lambda x: x[1] - x[0])
    a0 = int(s * fps); a1 = int(e * fps)
    seg_on = om[a0:a1]
    if seg_on.size < int(2 * fps):
        return seg_plan, 0.0
    center = int(mv * fps)
    half = int(max_shift * fps)
    lo = max(0, center - half)
    hi = min(ov.size - seg_on.size, center + half)
    if hi <= lo:
        return seg_plan, 0.0
    best = -1e18; blag = center
    for pos in range(lo, hi + 1):
        sc = float((ov[pos:pos + seg_on.size] * seg_on).sum())
        if sc > best:
            best = sc; blag = pos
    delta = (blag - center) / fps
    if abs(delta) < 0.15:
        return seg_plan, 0.0   # ほぼズレ無し → 触らない（既に合ってる場合は無害）
    new_plan = []
    for s2, e2, mv2 in seg_plan:
        if mv2 is None:
            new_plan.append((s2, e2, None))
        else:
            seglen = e2 - s2
            nm = min(max(0.0, mv2 + delta), max(0.0, vid_dur - seglen))
            new_plan.append((s2, e2, nm))
    return new_plan, delta

def measure_pos_chroma(music_audio, video_audio, m_t, mv_guess, sr=11025, half=4.0, search=4.0):
    """音楽の m_t 付近(±half秒)がMVのどこに当たるかをchromaで測る（mv_guess±search内で探索）。
    Remixでも効く（chroma=メロディ基準）。戻り: (true_mv_pos, confidence 0..1)。
    """
    try:
        mw0 = max(0, int((m_t - half) * sr)); mw1 = int((m_t + half) * sr)
        mwav = music_audio[mw0:mw1]
        v_start = max(0.0, mv_guess - search)
        v0 = int(v_start * sr); v1 = int((mv_guess + 2 * half + search) * sr)
        vwav = video_audio[v0:v1]
        if len(mwav) < sr or len(vwav) < sr:
            return mv_guess, 0.0
        _, cmm, fps = compute_features(mwav, sr)
        _, cvv, _ = compute_features(vwav, sr)
        F = cmm.shape[1]
        if cvv.shape[1] < F:
            return mv_guess, 0.0
        best, bestsc = 0, -1.0
        for p in range(cvv.shape[1] - F + 1):
            sc = float((cvv[:, p:p+F] * cmm).sum(axis=0).mean())
            if sc > bestsc:
                bestsc, best = sc, p
        # best=vwav内フレーム → (m_t-half) に対応するMV秒。m_t に直すには +half。
        true_pos = (v0 / sr) + best / fps + half
        return float(true_pos), float(bestsc)
    except Exception:
        return mv_guess, 0.0


def measure_bpm_precise(audio, sr=11025):
    """ビート位置に直線を当てはめて正確なBPMを測る。戻り: (bpm, 信頼度)

    librosa の推定値をそのまま使うと、フレーム分解能(約23ms)の丸めで
    1〜2%ずれることがある。ビート時刻の列に直線 y = a*n + b を当てはめ、
    傾き a を1拍の長さとすれば丸め誤差が平均化されて精度が上がる。
    信頼度は「直線からの最大ズレ」から出すので、テンポが揺れる曲では下がる。
    """
    try:
        import librosa
        a = np.asarray(audio, dtype=np.float32)
        # ★11025Hzではビート検出が拍を取りこぼし、BPMが0.2%ずれる
        #   （実測: 380拍/122.785 対 385拍/122.999）。判定に使うには粗いので、
        #   22050Hzへ上げてから測る。ここでの0.2%は口パクの生死を分ける。
        if sr < 22050:
            a = librosa.resample(a, orig_sr=sr, target_sr=22050)
            sr = 22050
        _, beats = librosa.beat.beat_track(y=a, sr=sr, units="time")
        beats = np.asarray(beats, dtype=float)
        if len(beats) < 16:
            return None, 0.0
        idx = np.arange(len(beats))
        slope, intercept = np.polyfit(idx, beats, 1)
        if slope <= 1e-6:
            return None, 0.0
        resid = beats - (intercept + slope * idx)
        # 信頼度は標準偏差で見る。最大ズレは1拍の外れ値に引きずられ、
        # 低いサンプリングレートでは正しいBPMでも0.3秒級の値が出てしまう
        # （実測: 11025Hzで最大317ms／標準偏差121ms、22050Hzでは21ms／8ms）。
        conf = float(max(0.0, min(1.0, 1.0 - float(resid.std()) / 0.05)))
        return float(60.0 / slope), conf
    except Exception:
        return None, 0.0


def verify_tempo_by_bpm(music_audio, video_audio, best_rate, sr=11025):
    """テンポ探索の結果を、両音源の実測BPM比と突き合わせる。

    戻り: (採用してよいか, 実測比 or None, 説明文)

    なぜ必要か:
      テンポ探索は「波形が一番一直線に揃う倍率」を選ぶが、同一音源でも
      別の倍率に高い点が付くことがある（実例: 等倍54%に対し×1.010が79%）。
      その結果、同じテンポの曲を1%ずらして乗せ、178秒で1.7秒ぶん口がズレた。
      両者のBPMを独立に測って比を取れば、同一音源なら1.000付近になるので、
      探索結果と食い違えば探索の方を捨てられる。
    """
    bm, cm = measure_bpm_precise(music_audio, sr)
    bv, cv = measure_bpm_precise(video_audio, sr)
    if bm is None or bv is None or min(cm, cv) < 0.5:
        return True, None, ""          # 測れないなら口を出さない
    ratio = bv / bm
    while ratio > 1.4:                 # 半分/倍で検出された場合を揃える
        ratio /= 2.0
    while ratio < 0.72:
        ratio *= 2.0
    if abs(ratio - best_rate) > 0.005 and abs(ratio - 1.0) <= 0.005:
        return (False, ratio,
                f"  ⚖️ 実測BPM {bm:.2f} と {bv:.2f} はほぼ同じ（比 {ratio:.4f}）"
                f" → ×{best_rate:.3f} は採用しません（同一テンポと判断）")
    return True, ratio, ""


def find_best_mv_tempo(video_audio, music_audio, sr=11025, window_sec=SEG_WINDOW_SEC):
    """MVを色々な倍率に伸縮し、曲と波形が最も一貫して合う倍率を探す（BPM検出に頼らない）。
    各倍率で「曲の窓ごとの“生”ベスト一致位置」が一直線（順番通り）に並ぶ度合い(locked率)を測り、最良を返す。
    間違ったテンポだと位置が一直線から外れていくので、locked率が最大の倍率＝正しいテンポ。
    戻り: (best_rate, best_lock 0..1)
    """
    try:
        ov, cv0, fps = compute_features(video_audio, sr)
        om, cm, _    = compute_features(music_audio, sr)
        # ★キー（調）のズレを先に打ち消す。
        #   DJのRemixはキーを上げ下げすることが普通にあり、キーがずれると
        #   クロマ（メロディの指紋）が回転して同じ曲でも全く一致しなくなる。
        #   （実測: 1半音ずれるだけで一直線度100%→15%、テンポまで誤検出する）
        #   ここでMVのクロマを推定ぶん回しておけば、キー違いのRemixでも
        #   本来のテンポ・対応位置が見つかる。回転は12次元の巡回シフトだけなので
        #   コストはほぼゼロ。ズレが無ければ0回転＝従来と同じ動作。
        _k_shift = 0
        try:
            _k, _kconf = estimate_semitone_shift(video_audio, music_audio, sr)
            if _k and _kconf >= 0.05:
                _k_shift = int(_k)
                cv0 = np.roll(cv0, _k_shift, axis=0)
        except Exception:
            _k_shift = 0
        win = max(8, int(window_sec * fps))
        n_win = max(1, int(cm.shape[1] // win))
        UNIFORM = 1.0 / np.sqrt(12)
        # 音程内容のある曲の窓だけ集める
        mwins = []
        for w in range(n_win):
            s = w * win; e = s + win
            if e > cm.shape[1]:
                break
            seg = cm[:, s:e]
            if float(seg.max(axis=0).mean()) >= UNIFORM * 1.35:
                mwins.append((w, seg))
        if len(mwins) < 6:
            return 1.0, 0.0

        Torig = cv0.shape[1]; x0 = np.arange(Torig)

        def stretched_cv(r):
            if abs(r - 1.0) < 1e-6:
                return cv0
            Tnew = max(8, int(round(Torig / r)))
            xi = np.linspace(0, Torig - 1, Tnew)
            cv = np.vstack([np.interp(xi, x0, cv0[b]) for b in range(12)])
            nrm = np.linalg.norm(cv, axis=0, keepdims=True); nrm[nrm == 0] = 1.0
            return cv / nrm

        def lock_of(cv, tol_sec=1.0):
            res = []
            for (w, seg) in mwins:
                F = seg.shape[1]
                if cv.shape[1] < F:
                    continue
                total = None
                for b in range(12):
                    c = correlate(cv[b], seg[b], mode='valid', method='fft')
                    total = c if total is None else total + c
                pos = int(np.argmax(total))
                sc = float((cv[:, pos:pos+F] * seg).sum(axis=0).mean())
                if sc >= SEG_SCORE_TH:
                    res.append(pos - w * win)     # 一直線（順番通り）なら一定値
            if len(res) < 6:
                return 0.0
            med = float(np.median(res))
            tol = max(tol_sec * fps, 1)
            return float(np.mean([abs(x - med) <= tol for x in res]))

        def search(rate_list, tol_sec):
            scored = [(r, lock_of(stretched_cv(r), tol_sec)) for r in rate_list]
            bl = max(lk for _, lk in scored)
            plateau = [r for (r, lk) in scored if lk >= bl - 0.03]
            return (float(np.median(plateau)) if plateau else 1.0), bl

        # テンポ探索：粗く広く → 当たり付近を細かく、の2段構え。
        # ★範囲が命：DJ Edit/Remixは原曲(例105BPM)をハウス基準(125BPM前後)へ
        #   上げることが多く、+20%前後の倍率は普通に起こる。以前は上限1.14までしか
        #   探しておらず、正解が範囲外の曲（実例: x1.19のDj Dark Remix）を
        #   「どのテンポでも揃わない＝別アレンジ」と誤判定して同期を諦めていた。
        #   粗4%刻みで 0.76〜1.40 を覆い、最良付近だけ1%刻みで詰めることで、
        #   探索点数をほぼ増やさずに守備範囲を大きく広げる。
        coarse_rates = [round(0.76 + 0.04 * i, 3) for i in range(17)]   # 0.76〜1.40
        coarse_scored = [(r, lock_of(stretched_cv(r), 1.0)) for r in coarse_rates]
        lock_1p0 = next((lk for (r, lk) in coarse_scored if abs(r - 1.0) < 1e-6), 0.0)
        c_best = max(lk for _, lk in coarse_scored)
        c_plateau = [r for (r, lk) in coarse_scored if lk >= c_best - 0.03]
        center = float(np.median(c_plateau)) if c_plateau else 1.0
        # 粗探索の刻み(4%)を±で覆うように、中心付近を1%刻みで詰める
        fine_rates = [round(center + 0.01 * k, 3) for k in range(-4, 5)]
        fine_rates = [r for r in fine_rates if 0.70 <= r <= 1.50]
        fine_scored = [(r, lock_of(stretched_cv(r), 1.0)) for r in fine_rates]

        scored = coarse_scored + fine_scored
        best_lock = max(lk for _, lk in scored)
        best_r_arg = max(scored, key=lambda t: t[1])[0]
        # プラトー中央を採る（ノイズに強い）。ただし遠く離れた別ピークは混ぜない。
        plateau = [r for (r, lk) in scored
                   if lk >= best_lock - 0.03 and abs(r - best_r_arg) <= 0.06]
        best_rate = float(np.median(plateau)) if plateau else float(best_r_arg)
        return best_rate, best_lock, lock_1p0
    except Exception as e:
        print(f"  (テンポ探索失敗: {e})")
        return 1.0, 0.0, 0.0


def measure_tempo_drift(video_audio, music_audio, sr=11025, win_sec=6.0):
    """曲の各所が「MVの何秒に当たるか」を測り、その並びの傾きからテンポ比を出す。

    なぜ必要か:
      find_best_mv_tempo の「一直線度」は、窓ごとの対応位置が中央値から
      ±1秒以内に収まる割合で採点する。テンポ差が小さい／曲が短いと、
      等倍のままでもズレが1秒以内に収まってしまい、等倍も正解も100%になって
      差が出ない（実測: 70秒の曲でMVが2%遅い → ×1.025も等倍も一直線度100%、
      補正されず最後で1.4秒ズレた）。
      BPMを数える方法は「140を70や93と数える」取り違えがあり根拠に使えない
      （実測: 同じ曲で 93.15 / 70.00 / 91.47 と出た）。
      ここでは拍を数えず、ズレそのものを測る。前半でMVと0.0秒ずれ、
      後半で0.7秒ずれていれば、その間にテンポ差の分だけ離れていったということ。

    やり方: 6秒窓を3秒おきに取り、各窓をMV全体と照合して一番合う位置を求める
      （クロマで位置を決め、オンセットで細かく詰める）。窓の時刻とMV位置の組に
      外れ値に強い直線（Theil-Sen）を当て、直線に乗る点だけで引き直す。
      構成を並べ替えたEditは直線に乗らない点が多くなるので、点の数・範囲・
      残差の条件を満たさない時は「わからない」を返す。

    戻り: (MV倍率 or None, 情報dict)
      倍率は find_best_mv_tempo と同じ向き（MVを何倍速にすれば曲に合うか）。
    """
    info = {"n": 0, "inliers": 0, "span": 0.0, "sigma": None, "se": None, "drift": 0.0}
    try:
        ov, cv, fps = compute_features(video_audio, sr)
        om, cm, _ = compute_features(music_audio, sr)
        try:
            _k, _kconf = estimate_semitone_shift(video_audio, music_audio, sr)
            if _k and _kconf >= 0.05:
                cv = np.roll(cv, int(_k), axis=0)
        except Exception:
            pass
        win = max(16, int(round(win_sec * fps)))
        step = max(4, win // 2)
        Tv = cv.shape[1]
        if Tv <= win or cm.shape[1] <= win:
            return None, info
        UNIFORM = 1.0 / np.sqrt(12)
        pts = []
        for s in range(0, cm.shape[1] - win + 1, step):
            seg = cm[:, s:s + win]
            if float(seg.max(axis=0).mean()) < UNIFORM * 1.35:
                continue                                   # 音程の無い窓（無音・SE）は使わない
            total = None
            for b in range(12):
                c = correlate(cv[b], seg[b], mode='valid', method='fft')
                total = c if total is None else total + c
            ch = total / float(win)                        # 平均コサイン類似度（0〜1）
            so = om[s:s + win]; so = so - so.mean()
            oc = correlate(ov, so, mode='valid', method='fft') / (float(win) * (so.std() + 1e-9))
            score = ch + 0.5 * oc
            k = int(np.argmax(score))
            if float(ch[k]) < SEG_SCORE_TH:
                continue
            off = 0.0                                      # 放物線補間で1フレーム未満まで詰める
            if 0 < k < len(score) - 1:
                y0, y1, y2 = score[k - 1], score[k], score[k + 1]
                d = (y0 - 2 * y1 + y2)
                if d < 0:
                    off = float(np.clip(0.5 * (y0 - y2) / d, -0.5, 0.5))
            pts.append(((s + win / 2.0) / fps, (k + off + win / 2.0) / fps))
        info["n"] = len(pts)
        if len(pts) < 6:
            return None, info
        t = np.array([p[0] for p in pts]); m = np.array([p[1] for p in pts])
        # Theil-Sen（10秒以上離れた2点の傾きの中央値）
        sl = [(m[j] - m[i]) / (t[j] - t[i]) for i in range(len(t)) for j in range(i + 1, len(t))
              if t[j] - t[i] >= 10.0]
        if len(sl) < 5:
            return None, info
        k0 = float(np.median(sl)); c0 = float(np.median(m - k0 * t))
        inl = np.abs(m - (k0 * t + c0)) <= 0.25
        if inl.sum() < max(6, int(0.6 * len(pts))):
            return None, info
        ti, mi = t[inl], m[inl]
        span = float(ti.max() - ti.min())
        dur = float(len(music_audio)) / sr
        if span < max(25.0, 0.35 * dur):
            return None, info
        A = np.vstack([ti, np.ones_like(ti)]).T
        (k1, c1), *_ = np.linalg.lstsq(A, mi, rcond=None)
        res = mi - (k1 * ti + c1)
        sigma = float(np.sqrt(np.sum(res ** 2) / max(1, len(ti) - 2)))
        se = sigma / (np.sqrt(np.sum((ti - ti.mean()) ** 2)) + 1e-9)
        info.update(inliers=int(inl.sum()), span=span, sigma=sigma, se=float(se),
                    drift=float((k1 - 1.0) * span))
        if sigma > 0.12:
            return None, info                              # 直線に乗りきらない＝信用しない
        return float(k1), info
    except Exception as e:
        info["error"] = str(e)
        return None, info


def estimate_semitone_shift(video_audio, music_audio, sr=11025):
    """MVに対して曲が何半音ずれているかを推定する。戻り: (半音0..11, 確信度0..1)

    DJ Editは「レコードを速く回す」やり方で作られることが多く、その場合
    テンポと一緒に音程も上がる（×1.20なら約+3.16半音）。音程がずれたまま
    照合すると、同じ曲でもクロマ（メロディ）が一致せず「別アレンジ」と
    誤判定される（実測: 3半音ずれるだけで一直線度100%→10%）。
    ここでは曲全体の平均クロマ（キーの指紋）を12通り回して最も合う回転量を探す。
    確信度は1位と2位の差＝はっきり1つに決まったかどうか。
    """
    try:
        _ov, cv, _ = compute_features(video_audio, sr)
        _om, cm, _ = compute_features(music_audio, sr)
        pv = np.asarray(cv, dtype=np.float64).mean(axis=1)
        pm = np.asarray(cm, dtype=np.float64).mean(axis=1)
        if pv.shape[0] != 12 or pm.shape[0] != 12:
            return 0, 0.0
        pv = pv - pv.mean(); pm = pm - pm.mean()
        nv = float(np.linalg.norm(pv)); nm = float(np.linalg.norm(pm))
        if nv < 1e-9 or nm < 1e-9:
            return 0, 0.0
        pv /= nv; pm /= nm
        scores = [float(np.dot(np.roll(pv, k), pm)) for k in range(12)]
        best = int(np.argmax(scores))
        ordered = sorted(scores, reverse=True)
        conf = max(0.0, float(ordered[0] - ordered[1]))
        return best, conf
    except Exception:
        return 0, 0.0


def looks_like_varispeed(video_audio, music_audio, rate, sr=11025,
                         min_conf=0.05, tol_semitone=0.7):
    """このテンポ差が「レコードを速く回した」ものか（音程も一緒に動いたか）を判定。

    速度比 rate に対して、音程は 12*log2(rate) 半音だけ上がるはず。
    実測したキーのズレがそれと一致すれば varispeed（音程ごと変化）と判断する。
    一致しなければ、音程を保ったままテンポだけ変えた編集（atempo系）とみなす。
    """
    try:
        rate = float(rate)
        if not np.isfinite(rate) or rate <= 0:
            return False, 0, 0.0
        shift, conf = estimate_semitone_shift(video_audio, music_audio, sr)
        expected = (12.0 * np.log2(rate)) % 12.0
        d = abs(float(shift) - expected)
        d = min(d, 12.0 - d)           # 12半音で一周するので近い方を採る
        return bool(conf >= min_conf and d <= tol_semitone), shift, conf
    except Exception:
        return False, 0, 0.0


def make_tempo_adjusted_mv(video_path, rate, tmp_dir, varispeed=False):
    """MVを rate 倍のテンポに補正した動画を作る（rate>1=速く=短く / <1=遅く=長く）。
    曲BPM÷MV BPM をrateに渡すと、MVが曲のテンポに揃う。失敗時 None。

    varispeed=True のときは「レコードを速く回す」補正にする。テンポと一緒に
    音程も上がるので、そうやって作られたDJ Edit（原曲を丸ごと早回し）と
    音程まで揃い、クロマ照合・HuBERT照合が本来の精度で働くようになる。
    False のときは従来どおり音程を保ってテンポだけ変える（atempo）。
    """
    try:
        if rate <= 0:
            return None
        out = Path(tmp_dir) / ("mv_tempo_adj_vs.mp4" if varispeed
                               else "mv_tempo_adj.mp4")
        if varispeed:
            # 一旦44.1kHzに揃えてから再生速度そのものを変える（音程も同じ比で動く）
            af = (f"aresample=44100,asetrate=44100*{rate:.6f},"
                  f"aresample=44100")
        else:
            af = f"atempo={rate:.6f}"
        # 映像: rate倍速。
        # ★setpts だけだと、速めた時（rate>1）に間引くフレームの選び方が
        #   「切り捨て」になり、映像が音より一定で遅れる
        #   （実測: ×1.02で1.6フレーム≒53ms、×1.19で2.0フレーム≒66ms 遅れ。
        #     遅くする方向は0）。元のfpsに「四捨五入」で揃え直すと、
        #   どの倍率でも理屈上の最小（±0.5フレーム）に収まる（実測 最大0.6）。
        _src_fps = 30.0
        try:
            _pr = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=avg_frame_rate,r_frame_rate",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
                capture_output=True, text=True, errors="replace").stdout.split()
            for _v in _pr:
                _n, _, _d = _v.partition("/")
                _f = float(_n) / float(_d or 1)
                if 5.0 <= _f <= 120.0:
                    _src_fps = _f
                    break
        except Exception:
            _src_fps = 30.0
        cmd = ["ffmpeg", "-y", "-i", str(video_path),
               # PTS-STARTPTS（開始を0に数え直す）は使わない。映像と音声で開始時刻が
               # 違うファイルだと、映像だけ数え直すと音とのタイミングが崩れるため。
               "-filter:v", (f"setpts=PTS/{rate:.6f},"
                             f"fps=fps={_src_fps:.6f}:round=near"),
               "-filter:a", af,
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
               "-c:a", "aac", "-b:a", "192k", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        if r.returncode == 0 and out.exists() and out.stat().st_size > 0:
            return out
        print(f"  (テンポ補正エンコード失敗)")
    except Exception as e:
        print(f"  (テンポ補正失敗: {e})")
    return None


def refine_segment_start(video_audio, music_audio, music_start, mv_start, sr=11025):
    """セグメントのMV開始位置を波形相関で微調整（±0.7秒）"""
    try:
        chunk = 8 * sr  # 8秒で照合
        m_s = int(music_start * sr)
        m = music_audio[m_s : m_s + chunk]
        if len(m) < sr: return mv_start
        v_s = int(max(0, (mv_start - 0.7) * sr))
        v_e = int((mv_start + 0.7) * sr) + len(m)
        v = video_audio[v_s : v_e]
        if len(v) < len(m): return mv_start
        c = correlate(v, m, mode='valid', method='fft')
        denom = np.sqrt((v**2).sum() * (m**2).sum()) + 1e-9
        peak = int(np.argmax(c))
        if c[peak] / denom > 0.25:
            return (v_s + peak) / sr
    except Exception:
        pass
    return mv_start

# ============================================================
# マッシュアップ: VJモード（曲ごとに映像切り替え）
# ============================================================

def classify_mashup_segments(mashup_path, song_audios, sr=11025, window_sec=5.0):
    """
    マッシュアップを時間窓ごとに「どの曲が流れているか」分類。
    song_audios: [(name, np.array), ...]
    戻り値: [(start_sec, end_sec, song_index), ...]
    """
    m = wav_to_array_path(mashup_path, sr)
    mashup_dur = len(m) / sr

    # 各曲のクロマ特徴を事前計算
    hop = 2048
    song_chromas = []
    for name, audio in song_audios:
        ch, fps = chroma_for_loop(audio, sr, hop=hop)
        song_chromas.append(ch)

    cm, fps = chroma_for_loop(m, sr, hop=hop)
    win_frames = max(4, int(window_sec * fps))
    n_windows = max(1, cm.shape[1] // win_frames)

    assignments = []
    for w in range(n_windows):
        s = w * win_frames
        e = min(s + win_frames, cm.shape[1])
        seg = cm[:, s:e]
        seg_flat = seg.mean(axis=1)  # この窓の平均クロマ

        scores = []
        for idx, sc in enumerate(song_chromas):
            song_means = []
            step = max(1, win_frames // 2)
            for ss in range(0, max(1, sc.shape[1] - win_frames), step):
                cand = sc[:, ss:ss+win_frames].mean(axis=1)
                sim = float(np.dot(seg_flat, cand) /
                            (np.linalg.norm(seg_flat) * np.linalg.norm(cand) + 1e-9))
                song_means.append(sim)
            scores.append(max(song_means) if song_means else 0)
        best_song = int(np.argmax(scores))
        best_score = scores[best_song]
        second = sorted(scores, reverse=True)[1] if len(scores) >= 2 else 0.0
        # 信頼度が低い窓は -1（フィラー＝フェス映像に逃がす）
        if best_score < 0.55 or (best_score - second) < 0.04:
            assignments.append(-1)
        else:
            assignments.append(best_song)

    # メディアンフィルタでチラつき除去
    if len(assignments) >= 3:
        assignments = list(median_filter(np.array(assignments), size=3))

    # 連続区間にまとめる
    segments = []
    seg_start = 0
    cur = assignments[0]
    for w in range(1, len(assignments)):
        if assignments[w] != cur:
            segments.append((seg_start * window_sec,
                             w * window_sec, int(cur)))
            seg_start = w
            cur = assignments[w]
    segments.append((seg_start * window_sec, mashup_dur, int(cur)))
    return segments

def download_festival_filler(tmp_dir, tag):
    """マッシュアップ曖昧区間用に「music festival edm」を検索しランダム1本DL"""
    import random
    print(f"     🎉 フィラー映像を検索中（music festival edm）...")
    results = search_youtube_mv("music festival edm crowd", n=8)
    if not results:
        return None
    pick = random.choice(results)
    url = f"https://www.youtube.com/watch?v={pick['id']}"
    fdir = tmp_dir / f"filler_{tag}"; fdir.mkdir(exist_ok=True)
    out = fdir / "filler.mp4"
    ytdlp_run([
        "-f","bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]",
        "--no-playlist","--merge-output-format","mp4","-o",str(out), url], capture_output=True)
    if not out.exists():
        cands = list(fdir.glob("filler.*")); out = cands[0] if cands else None
    if out:
        print(f"     ✅ {pick['title']}")
    return out

def make_vj_mashup(mashup_path, song_names, loop_path, output_path, tmp_dir):
    """マッシュアップをVJ風に: 各曲のMVを検出セグメントで切り替え"""
    print(f"\n  🎛  VJモード: {len(song_names)}曲を検出")
    for i, s in enumerate(song_names, 1):
        print(f"     [{i}] {s}")

    # 各曲のMVをダウンロード
    videos = []
    for i, song in enumerate(song_names):
        print(f"\n  🔍 [{i+1}/{len(song_names)}] {song} のMVを検索中...")
        results, used_q, used_remix = smart_search_mv(song, 1)
        if used_remix:
            print(f"     ✨ Remix版MVを使用")
        if not results:
            print(f"     ⚠️  見つからず → 別の曲のMVで代用")
            videos.append(None)
            continue
        print(f"     ✅ {results[0]['title']}")
        url = f"https://www.youtube.com/watch?v={results[0]['id']}"
        vdir = tmp_dir / f"song_{i}"
        vdir.mkdir(exist_ok=True)
        out = vdir / "video.mp4"
        ytdlp_run([
            "-f","bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]",
            "--no-playlist","--merge-output-format","mp4","-o",str(out), url
        ], capture_output=True)
        if not out.exists():
            cands = list(vdir.glob("video.*"))
            out = cands[0] if cands else None
        videos.append(out)

    # 各曲の音声を抽出（分類用）
    print(f"\n  🔍 マッシュアップを解析中（どの曲がいつ流れているか）...")
    song_audios = []
    for i, (song, vid) in enumerate(zip(song_names, videos)):
        if vid and has_audio(vid):
            audio = wav_to_array_path(vid, duration=240)
        else:
            audio = np.zeros(11025)  # ダミー
        song_audios.append((song, audio))

    segments = classify_mashup_segments(mashup_path, song_audios)

    print(f"\n  🎬 検出されたセグメント構成:")
    for s, e, idx in segments:
        if idx == -1:
            print(f"     {s:6.1f}秒 〜 {e:6.1f}秒 : 🎬 別MVで代用（曲が曖昧な区間）")
        else:
            print(f"     {s:6.1f}秒 〜 {e:6.1f}秒 : {song_names[idx]}")

    # 映像セグメントを作成
    mashup_dur = get_audio_duration_accurate(mashup_path)
    video_positions = [0.0] * len(videos)  # 各MVの再生位置を記憶
    seg_files = []

    # フェス廃止: 曖昧区間/MV取得失敗区間は「取得済みのいずれかのMV」で埋める
    valid_vids = [v for v in videos if v and get_duration(v) > 0.5]
    fill_turn = 0

    for si, (s, e, idx) in enumerate(segments):
        seg_dur = e - s
        if seg_dur < 0.5: continue
        out_seg = tmp_dir / f"seg_{si}.mp4"
        vid = videos[idx] if idx >= 0 else None

        # 曲が曖昧(idx==-1) or MV取得失敗 or MVが壊れている → 別MVをループで代用
        if idx == -1 or vid is None or get_duration(vid) <= 0.5:
            if valid_vids:
                fv = valid_vids[fill_turn % len(valid_vids)]
                fill_turn += 1
                make_filler_segment(fv, seg_dur, out_seg, tmp_dir)
            else:
                # MVが1本も取れていない → 黒画面で破綻回避（フェスは使わない）
                run(["ffmpeg","-y","-f","lavfi",
                     "-i",f"color=c=black:s=1280x720:d={seg_dur:.3f}:r=30",
                     *ENC_ARGS,"-an",str(out_seg)])
        else:
            vid_dur = get_duration(vid)
            start_pos = video_positions[idx]
            if start_pos + seg_dur > vid_dur:
                start_pos = 0.0  # 足りなければ最初から
            video_positions[idx] = start_pos + seg_dur
            run(["ffmpeg","-y","-ss",f"{start_pos:.3f}","-i",str(vid),
                 "-t",f"{seg_dur:.3f}",
                 "-vf",VF_NORM,*ENC_ARGS,"-an",str(out_seg)])
        seg_files.append(out_seg)

    # 結合
    print(f"\n  🔗 映像を結合中...")
    list_file = tmp_dir / "concat.txt"
    with open(list_file, "w") as f:
        for seg in seg_files:
            f.write(f"file '{seg}'\n")
    combined = tmp_dir / "combined.mp4"
    run(["ffmpeg","-y","-f","concat","-safe","0",
         "-i",str(list_file),"-c","copy",str(combined)])

    # 映像が音声より短い場合はMVで延長（フェスは使わない・長さ完全一致の保証）
    _pad_src = valid_vids[0] if valid_vids else Path("__NOFILL__")
    combined = ensure_video_length(combined, mashup_dur, _pad_src, tmp_dir)

    # 音楽と合成
    print(f"  🎵 音楽と合成中...")
    run(["ffmpeg","-y",
         "-i",str(combined),"-i",str(mashup_path),
         "-map","0:v:0","-map","1:a:0",
         "-c:v","copy","-c:a","aac","-b:a","320k",
         "-t",f"{mashup_dur:.3f}","-movflags","+faststart",
         str(output_path)])

    mb = output_path.stat().st_size / 1024 / 1024
    print(f"  ✅ 完成: {output_path.name} ({mb:.1f} MB)")

# ============================================================
# 通常処理
# ============================================================

def _ensure_dtw_libs():
    """librosa と fastdtw が使えるか確認（無ければインストール試行）"""
    try:
        import librosa, fastdtw
        return True
    except Exception:
        try:
            import sys as _sys
            subprocess.run([_sys.executable, "-m", "pip", "install",
                            "librosa", "fastdtw", "--break-system-packages", "-q"],
                           capture_output=True, timeout=300)
            import librosa, fastdtw
            return True
        except Exception:
            return False

def _ytdlp_update_cmd():
    """そのMacの yt-dlp を実際に更新できるコマンドを返す。

    なぜ必要か: brew で入れた人と pip で入れた人がいる。
      `brew upgrade yt-dlp` は pip 版には効かない（Error: No available formula）。
      実例: 2026-10-29 仲間のMacで
        「You installed yt-dlp with pip or using the wheel from PyPi」
      と警告が出ているのに、ツールは brew を案内していた。
    """
    try:
        import shutil as _sh
        p = _sh.which("yt-dlp") or ""
        if p:
            # Homebrew配下なら brew、それ以外（pipx/pip/venv）は pip
            if "/Cellar/" in p or "/homebrew/" in p or p.startswith("/usr/local/bin"):
                r = subprocess.run(["brew", "list", "yt-dlp"],
                                   capture_output=True, text=True)
                if r.returncode == 0:
                    return "brew upgrade yt-dlp"
    except Exception:
        pass
    return "pip3 install -U yt-dlp      （brewで入れた人は  brew upgrade yt-dlp ）"


def _download_fail_hints():
    """ダウンロード失敗時の原因を、実際に多い順に案内する。

    なぜ必要か:
      これまでは「ネット接続」「yt-dlpが古い」の2つしか出していなかったが、
      実際に仲間のMacで起きた失敗は どちらでもなく、ほぼ全部が
      「ブラウザのCookieを読めていない → YouTubeに未ログイン扱い → 403」だった。
      （例: Safariを選んだが、ターミナルに フルディスクアクセス が無く
        Cookies.binarycookies が Operation not permitted で読めない）
      原因が書いていないと本人も直しようがないので、ここで名指しする。
    """
    b = ""
    try:
        b = (load_config() or {}).get("cookies_browser", "") or ""
    except Exception:
        b = ""
    _label = {"chrome": "Google Chrome", "brave": "Brave", "edge": "Microsoft Edge",
              "firefox": "Firefox", "safari": "Safari", "none": "Cookieを使わない設定"}
    _now = _label.get(b, b) if b else "未設定"

    print("   ── 多い順に、原因と直し方 ──")
    print(f"   ① ブラウザのCookieが読めていない（403 Forbidden の一番の原因）　いまの設定: {_now}")
    if b == "safari":
        print("      Safariは『ターミナルにフルディスクアクセス』が無いとCookieを読めません。")
        print("      → Chrome に切り替えるのが確実です（ChromeでYouTubeにログインしておく）")
    elif b in ("none", ""):
        print("      Cookieを使わない設定だと、YouTubeにボット判定されて弾かれることがあります。")
    else:
        print(f"      {_now} でYouTubeにログインしているか確認してください。")
    print("      切り替え方: ターミナルで  rm ~/.dj_video_maker/config.json")
    print("      → もう一度ツールを起動すると、ブラウザを選び直せます（Chrome推奨）")
    print("   ② その動画が 年齢制限 / 地域制限 / 限定公開 の可能性 → 別のURLで試してください")
    print("   ③ ネット接続を確認してください")
    print(f"   ④ yt-dlp が古い可能性（いま {_YTDLP_EXE_VER or '?'}）→ ツールが自動で更新します。")
    print("      直らない時はターミナルで:  mkdir -p ~/.dj_video_maker/bin && curl -L -o "
          "~/.dj_video_maker/bin/yt-dlp " + _STATIC_YTDLP_URL + " && chmod +x ~/.dj_video_maker/bin/yt-dlp")


def download_video(url, out_dir):
    print(f"\n🎬 映像をダウンロード中...")
    out = out_dir / "video.mp4"
    _r = ytdlp_run([
        "-f","bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]",
        "--no-playlist","--merge-output-format","mp4","-o",str(out), url
    ])
    if not out.exists():
        # ★ダウンロードの途中で止まった残骸（video.f398.mp4.part 等）を拾わない。
        #   以前は video.* に当てはまるものを何でも「ダウンロードできた映像」として
        #   返していた。実例: 2026-11-16 anc「Love Tonight」。403で失敗したあと
        #   残っていた video.f398.mp4.part（映像だけ・途中まで）を拾い、
        #   「映像に音声なしで同期不能 → MVをループさせて埋めます」と進んで、
        #   同期していない途切れた映像を ✅完成 として出していた
        #   （同じ回の You're Under Arrest も同様）。
        #   yt-dlp が失敗を返した時、または完成ファイルの形をしていない時は失敗にする。
        _junk = (".part", ".ytdl", ".temp", ".tmp")
        candidates = [c for c in out_dir.glob("video.*")
                      if not c.name.endswith(_junk) and ".part" not in c.name
                      and not re.search(r"\.f\d+\.", c.name)]
        if getattr(_r, "returncode", 0) != 0:
            candidates = []
        for _left in out_dir.glob("video.*"):          # 残骸は消す（次の候補やリトライで拾わない）
            if _left not in candidates:
                try:
                    _left.unlink()
                except OSError:
                    pass
        if not candidates:
            print("❌ 映像をダウンロードできませんでした。")
            _download_fail_hints()
            # ★以前は sys.exit(1) で「プログラムごと終了」していた。
            #   SystemExit は曲ごとの except Exception をすり抜けるので、
            #   1曲のダウンロード失敗で残りの曲が全部作られずに終わっていた
            #   （詳細ログ: anc 11曲中8曲目 / 8曲中7曲目で全体が停止）。
            #   呼び出し側は None を「この候補はダメ → 次の候補へ」と扱う。
            return None
        out = candidates[0]
    print(f"  ✅ 完了")
    return out


def verify_candidate_by_waveform(music_path, video_path, music_dur=None,
                                 sr=11025, probe_sec=30.0, min_score=0.55):
    """自動選択で掴んだ候補MVが『本当にこの曲か』を波形で確認する。

    タイトル一致＋再生数で選んだ候補には、別曲（例:「Ayo」を探して
    再生数の多い「Loyal」を掴む）が紛れうる。曲の中盤から数十秒を切り出し、
    候補MVの音声全体を生波形NCCで走査して最良一致を測る。同一音源なら
    強いピークが立ち、別曲なら立たない。戻り値: (ok: bool, score: float)。

    照合エンジン(waveform_track_plan)と同じ生波形NCC原理の軽量版。追加の
    ダウンロードは不要（掴んだ候補の音声を使うだけ）で、数秒で判定できる。
    """
    try:
        music = wav_to_array_path(music_path, sr=sr)
        if music is None or len(music) < sr * 3:
            return True, 0.0   # 判定不能時は従来どおり通す（安全側）
        vid = wav_to_array_path(video_path, sr=sr, duration=360)
        if vid is None or len(vid) < sr * 3:
            return True, 0.0
    except Exception:
        return True, 0.0

    # 曲の中盤付近から probe_sec 秒を「問い合わせ窓」に使う（イントロ無音を避ける）
    n = len(music)
    win = int(min(probe_sec, max(6.0, (n / sr) * 0.5)) * sr)
    win = max(win, sr * 4)
    start = max(0, (n - win) // 2)
    q = music[start:start + win]
    if len(q) < sr * 3:
        return True, 0.0

    # 音の大まかな時間エンベロープ（振幅の包絡）で照合する。
    # 生サンプルの位相まで一致させる必要はなく、「どの時間にどれだけ鳴るか」の
    # 形が一致すれば同一音源。包絡なら間引いても情報が壊れず、高速で頑健。
    def envelope(x, hop):
        m = (len(x) // hop) * hop
        if m < hop:
            return np.array([], dtype=np.float32)
        return np.sqrt(np.mean((x[:m].reshape(-1, hop) ** 2), axis=1) + 1e-9)

    hop = int(0.05 * sr)   # 50ms毎の包絡（20fps相当）
    qe = envelope(q, hop)
    ve = envelope(vid, hop)
    if len(qe) < 20 or len(ve) < len(qe) + 5:
        return True, 0.0

    # 包絡の“変化量”（オンセット強度）で照合する。生の包絡だと、拍の平均的な
    # 強さが似ているだけの別曲まで高く出る。差分を取ると「どの瞬間に音が立ち上がる
    # か」という曲固有のリズム指紋になり、同一音源だけが高く一致する。
    def onset(e):
        d = np.diff(e)
        d[d < 0] = 0.0            # 立ち上がりだけ（減衰は無視）
        # 3タップの軽い平滑化。テンポやエンコード差でオンセット位置が
        # 1フレーム前後ずれても一致するよう、少しだけ時間方向ににじませる。
        if len(d) >= 3:
            k = np.array([0.25, 0.5, 0.25], dtype=np.float32)
            d = np.convolve(d, k, mode="same")
        return d
    qe = onset(qe)
    ve = onset(ve)
    if len(qe) < 20 or len(ve) < len(qe) + 5:
        return True, 0.0

    qe = qe - np.mean(qe)
    qn2 = np.linalg.norm(qe)
    if qn2 < 1e-6:
        return True, 0.0
    qe = qe / qn2

    # 包絡どうしの正規化相互相関でMV全体を走査（1フレーム=50ms刻み）
    L = len(qe)
    best = -1.0
    for off in range(0, len(ve) - L):
        seg = ve[off:off + L]
        seg = seg - np.mean(seg)
        sn = np.linalg.norm(seg)
        if sn < 1e-6:
            continue
        c = float(np.dot(qe, seg) / sn)
        if c > best:
            best = c
            if best >= 0.97:
                break
    ok = best >= min_score
    return ok, best


def is_static_video(video_path, samples=6):
    """ダウンロードした動画が実質"静止画"（ジャケ画像/音声のみアップロード）かを判定。
    均等な時刻のフレームを抜き、フレーム間の平均差分が極小なら静止画とみなす。"""
    try:
        dur = get_duration(video_path)
        if dur <= 1.0:
            return False
        W, H = 64, 36
        frames = []
        for i in range(samples):
            t = dur * (i + 1) / (samples + 1)
            r = subprocess.run(
                ["ffmpeg", "-v", "quiet", "-ss", f"{t:.2f}", "-i", str(video_path),
                 "-frames:v", "1", "-vf", f"scale={W}:{H},format=gray",
                 "-f", "rawvideo", "-"],
                capture_output=True)
            buf = r.stdout or b""
            if len(buf) >= W * H:
                frames.append(np.frombuffer(buf[:W * H], dtype=np.uint8).astype(np.float32))
        if len(frames) < 2:
            return False
        diffs = [float(np.mean(np.abs(frames[i] - frames[i - 1]))) for i in range(1, len(frames))]
        return float(np.mean(diffs)) < 2.0   # 0-255スケールで平均差<2 ≒ 実質静止
    except Exception:
        return False

import random

_FESTIVAL_CACHE = {}

def get_festival_filler_cached(tmp_dir):
    """
    フェス映像（music festival edm）を取得してキャッシュ。
    1回のツール実行中は使い回す（毎回DLしない）。複数本貯めてランダム性も確保。
    戻り値: フェス動画ファイルのリスト or None
    """
    key = "festival"
    cached = _FESTIVAL_CACHE.get(key, [])
    cached = [p for p in cached if Path(p).exists()]
    if len(cached) >= 2:
        return [Path(p) for p in cached]
    # 2本貯まるまで取得
    results = search_youtube_mv("music festival edm crowd", n=10)
    import random as _rnd
    _rnd.shuffle(results)
    fdir = tmp_dir / "festival_cache"; fdir.mkdir(parents=True, exist_ok=True)
    for r in results:
        if len(cached) >= 2: break
        out = fdir / f"fest_{r['id']}.mp4"
        if out.exists() and out.stat().st_size > 0:
            if str(out) not in cached: cached.append(str(out))
            continue
        ytdlp_run([
            "-f","bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]",
            "--no-playlist","--merge-output-format","mp4","-o",str(out),
            f"https://www.youtube.com/watch?v={r['id']}"], capture_output=True)
        if out.exists() and out.stat().st_size > 0:
            cached.append(str(out))
    _FESTIVAL_CACHE[key] = cached
    return [Path(p) for p in cached] if cached else None

def get_loop_videos(loop_path):
    """
    フィラー映像のソースを返す。
    フェス映像は廃止。実在パス（原曲MV/関連MV/フォルダ/ファイル）のみ使う。
    解決できない指定（旧"FESTIVAL"やダミー）は None を返し、呼び出し側で黒画面にする。
    """
    if str(loop_path) == "FESTIVAL":
        # フェス映像は廃止。取得しない（→ make_filler_segment 側で黒画面フォールバック）
        return None
    p = Path(loop_path)
    if not p.exists():
        return None
    if p.is_dir():
        vids = sorted([f for f in p.iterdir()
                       if f.suffix.lower() in [".mp4",".mov",".m4v",".webm",".avi"]])
        return vids if vids else None
    return [p]

def pick_loop(loop_path):
    """ランダムに1本選ぶ"""
    vids = get_loop_videos(loop_path)
    return random.choice(vids)

def make_filler_segment(loop_path, duration, out_path, tmp_dir=None,
                        frame_count=None):
    """フィラー映像をduration秒分作る。フォルダ指定なら複数動画をランダムにつなぐ。

    ★frame_count を受け取れることが重要。
      呼び出し側(vocal_sync)は生成物のフレーム数が要求と1枚でも違うと
      「失敗」とみなして純黒に差し替える(_make_black_no_mouth)。
      以前この関数は枚数を受け取れず、秒数指定でしか作れなかったため、
      端数で必ず枚数がズレて全フィラーが黒画面になっていた
      （実例: DANCE & SHOUT で168秒／全体の55%が真っ黒）。
    """
    vids = get_loop_videos(loop_path)
    # 壊れた素材(長さ0や読めないもの)を除外
    if vids:
        vids = [v for v in vids if get_duration(v) > 0.5]
    if not vids:
        # フェス映像が取れない（ネット無し等）→ 黒背景で埋める（最低限破綻させない）
        run(["ffmpeg","-y","-f","lavfi","-i",f"color=c=black:s=1280x720:d={duration:.3f}:r=30",
             *ENC_ARGS,"-an",str(out_path)])
        return
    if len(vids) == 1:
        # 単一ファイル: 従来のループ
        loop_dur = get_duration(vids[0])
        loops = int(duration / loop_dur) + 2
        run(["ffmpeg","-y","-stream_loop",str(loops),"-i",str(vids[0]),
             "-t",f"{duration:.3f}",
             "-vf",VF_NORM,*ENC_ARGS,"-an",str(out_path)])
        _fit_filler_frames(out_path, frame_count, tmp_dir)
        return

    # 複数ファイル: ランダムに切り替えながら埋める
    if tmp_dir is None:
        tmp_dir = out_path.parent
    pieces = []
    remaining = duration
    pi = 0
    last = None
    while remaining > 0.3:
        v = random.choice(vids)
        if len(vids) > 1 and v == last:
            v = random.choice([x for x in vids if x != last])
        last = v
        v_dur = get_duration(v)
        # 1カット5〜12秒くらいでランダムに
        cut = min(remaining, random.uniform(5, 12), v_dur)
        start = random.uniform(0, max(0.0, v_dur - cut))
        piece = tmp_dir / f"filler_{out_path.stem}_{pi}.mp4"
        run(["ffmpeg","-y","-ss",f"{start:.3f}","-i",str(v),
             "-t",f"{cut:.3f}",
             "-vf",VF_NORM,*ENC_ARGS,"-an",str(piece)])
        # 切り出しに成功（実ファイルがある）ものだけ採用
        if piece.exists() and piece.stat().st_size > 0:
            pieces.append(piece)
        remaining -= cut
        pi += 1

    # 有効なpieceが1つも無ければ黒背景で埋める（破綻回避）
    if not pieces:
        run(["ffmpeg","-y","-f","lavfi","-i",f"color=c=black:s=1280x720:d={duration:.3f}:r=30",
             *ENC_ARGS,"-an",str(out_path)])
        _fit_filler_frames(out_path, frame_count, tmp_dir)
        return

    if len(pieces) == 1:
        shutil.copy(pieces[0], out_path)
    else:
        list_file = tmp_dir / f"filler_concat_{out_path.stem}.txt"
        with open(list_file, "w") as f:
            for p_ in pieces:
                f.write(f"file '{p_}'\n")
        run(["ffmpeg","-y","-f","concat","-safe","0",
             "-i",str(list_file),"-c","copy",str(out_path)])
        # 結合に失敗（出力が無い/空）したら先頭pieceで代用
        if not out_path.exists() or out_path.stat().st_size == 0:
            shutil.copy(pieces[0], out_path)
    for p_ in pieces:
        p_.unlink(missing_ok=True)
    _fit_filler_frames(out_path, frame_count, tmp_dir)


def _fit_filler_frames(out_path, frame_count, tmp_dir=None):
    """フィラー映像を、要求されたフレーム数ちょうどに揃える。

    呼び出し側は厳密一致(==)で採否を決めるため、1枚でも違うと黒画面に
    差し替えられてしまう。足りなければ最終フレームで埋め、多ければ切る。
    frame_count が未指定なら何もしない（従来どおりの挙動）。
    """
    try:
        want = int(frame_count)
    except (TypeError, ValueError):
        return
    if want <= 0:
        return
    out_path = Path(out_path)
    if not out_path.exists() or out_path.stat().st_size == 0:
        return
    tmp_dir = Path(tmp_dir) if tmp_dir else out_path.parent
    fixed = tmp_dir / f"fit_{out_path.stem}.mp4"
    fixed.unlink(missing_ok=True)
    # 要求枚数を満たすのに必要な尺（30fps基準）＋余裕を、最終フレームの複製で確保する。
    # 固定5秒では大きく不足するケースがあった（元102枚に対し300枚要求で252枚止まり）。
    pad_sec = max(5.0, want / 30.0 + 2.0)
    # -frames:v で枚数を確定させる。足りない分は tpad で最終フレームを複製。
    run(["ffmpeg", "-y", "-i", str(out_path),
         "-vf", f"tpad=stop_mode=clone:stop_duration={pad_sec:.1f}",
         "-frames:v", str(want), *ENC_ARGS, "-an", str(fixed)])
    if fixed.exists() and fixed.stat().st_size > 0:
        shutil.move(str(fixed), str(out_path))
    else:
        fixed.unlink(missing_ok=True)


# 低信頼の口パク区間に、未検証の人物映像を出さないための専用経路。
# 通常のフィラーとは意図的に分離する。解析器が無い/落ちた/判定不能なら、
# 「顔なし」と推測せず抽象背景へ退避する（fail closed）。
_SAFE_BROLL_USED = {}
# 実写MVでは、検出済みの顔以外に見逃した人物がいないことを証明できない。
# 「口元が一切映らない」を絶対条件にするため、既定は実写Bロールを使わず
# 人物を生成しない抽象背景だけに固定する。
_ALLOW_REAL_SOURCE_SAFE_BROLL = True   # フィラー区間を「口が映らないと全フレーム認証できたMVカット」で埋める。
                                       #   Trueでも安全性は不変：全フレーム検査でMOUTH_ABSENTを
                                       #   確認できた区間だけ実写、少しでも口が出れば抽象背景へ退避。
                                       #   mediapipe(顔解析)が使えない環境では自動でグラデーションに退避。

# 波形・クロマ・音内容アラインのどれでも配置できなかった（＝別アレンジRemix等で
# 原曲MVと構造が合わない）時に、MVをどう扱うか。
#   True（既定）: 元祖版と同じく原曲MVを頭から素直に流す。同期は取れないので口パクは
#                 合わないが、5分ずっと抽象背景よりMVが見えている方が良い、という選択。
#   False       : 未証明の口を一切出さない最厳格。全編を認証Bロール/抽象背景にする。
REMIX_SHOW_MV_WHEN_UNMATCHED = True

# フィラー区間（MVに対応が無い＝Extendedで足したイントロ/アウトロ等）で、
# 「口が映らないカット」をMVから認証できなかった時の最終手段。
#   True（既定）: 抽象背景(紫)ではなくMV映像を出す。映像が重複してもよいので
#                 紫の画面を減らしたい、という方針。対応が無い区間なので
#                 そもそも同期を主張しておらず、口が映っても“ズレ”ではない。
#   False       : 従来どおり紫の抽象背景へ退避（未証明の口を一切出さない最厳格）。
FILLER_SHOW_MV_INSTEAD_OF_ABSTRACT = True
# ★フィラー用に「口元が映らないカット」をMV全編から探す処理を行うか。
#   この探索はMV全体を12fpsで顔解析するので1曲あたり中央値で約50秒かかる
#   （詳細ログ実測: 探索なし 42秒 / あり 91秒）。採用条件は「顔は検出できていて、
#   口だけが画面の外にある」状態が必要な長さの全フレームで続くことで、
#   2026-07〜11 の231曲・146回の探索で**採用は0回**、全部
#   「認証できる口元なしカットが無いため、MV映像で埋めます」に落ちていた。
#   結果が変わらない探索に毎回50秒払っていたので既定で止める。
#   （FILLER_SHOW_MV_INSTEAD_OF_ABSTRACT=False＝未認証なら抽象背景にする運用では、
#     探索の結果で見た目が変わるので、この設定に関係なく探索する）
SAFE_BROLL_SCAN_ENABLED = False


def _safe_video_frame_count(duration, fps=30.0):
    """durationをCFRの整数フレーム数へ変換する。"""
    try:
        duration = float(duration); fps = float(fps)
    except (TypeError, ValueError, OverflowError):
        return 1
    if not np.isfinite(duration) or not np.isfinite(fps) or fps <= 0.0:
        return 1
    return max(1, int(round(max(0.0, duration) * fps)))


def _decoded_video_frame_count(path):
    """映像の実フレーム数を返す。速度優先で3段階にフォールバックする。

    以前は常に -count_frames（全フレームをデコードして数える）を使っていたが、
    これはセグメントごと・全体で何度も呼ばれ、動画を繰り返しフルデコードするため
    非常に遅かった（波形一致で本編が数秒でも、ここで数十秒〜数分待たされる）。
    パケット計数はデコード不要で桁違いに速く、CFR動画なら枚数はデコードと一致する。
    """
    p = str(path)
    # ① パケット数（デコード不要・最速）。映像パケット=フレーム数（CFRなら厳密一致）。
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-count_packets", "-show_entries", "stream=nb_read_packets",
             "-of", "default=noprint_wrappers=1:nokey=1", p],
            capture_output=True, text=True, errors="replace")
        if r.returncode == 0:
            v = (r.stdout or "").strip().splitlines()
            if v and v[0] not in ("", "N/A"):
                c = int(v[0])
                if c > 0:
                    return c
    except (OSError, TypeError, ValueError, IndexError):
        pass
    # ② コンテナ申告の nb_frames（メタデータ読むだけ・速い）。
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames",
             "-of", "default=noprint_wrappers=1:nokey=1", p],
            capture_output=True, text=True, errors="replace")
        if r.returncode == 0:
            v = (r.stdout or "").strip().splitlines()
            if v and v[0] not in ("", "N/A"):
                c = int(v[0])
                if c > 0:
                    return c
    except (OSError, TypeError, ValueError, IndexError):
        pass
    # ③ 最後の手段：全デコードして数える（確実だが最も遅い）。
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames",
             "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames",
             "-of", "default=noprint_wrappers=1:nokey=1", p],
            capture_output=True, text=True, errors="replace")
        if r.returncode != 0:
            return None
        values = (r.stdout or "").strip().splitlines()
        if not values or values[0] in ("", "N/A"):
            return None
        count = int(values[0])
        return count if count >= 0 else None
    except (OSError, TypeError, ValueError, IndexError):
        return None


def _video_has_exact_frames(path, expected_frames):
    """非空ファイルだけでなく、全フレームが揃ったときだけTrue。"""
    try:
        expected_frames = int(expected_frames)
    except (TypeError, ValueError, OverflowError):
        return False
    p = Path(path)
    return bool(expected_frames > 0 and p.exists() and p.stat().st_size > 0
                and _decoded_video_frame_count(p) == expected_frames)


def _has_av_streams(path):
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, errors="replace")
        kinds = set((r.stdout or "").split())
        return r.returncode == 0 and {"video", "audio"}.issubset(kinds)
    except OSError:
        return False


def _profile_certifies_no_mouth(profile, expected_frames=None):
    """全サンプルが明示的 MOUTH_ABSENT のときだけ True。

    face=0、landmarksなし、旧profile、NaN、サンプル不足はすべて不明扱い。
    mouth_visible=False だけでは、単なる検出失敗や閉口を区別できないので
    決して安全判定に使わない。
    """
    if not profile or "mouth_absent" not in profile:
        return False
    try:
        absent = np.asarray(profile["mouth_absent"], dtype=float)
    except (TypeError, ValueError):
        return False
    if absent.ndim != 1 or len(absent) == 0 or not np.all(np.isfinite(absent)):
        return False
    if expected_frames is not None:
        try:
            # 1枚でも解析できなければ「全フレーム確認」ではないため不採用。
            if len(absent) < max(1, int(expected_frames)):
                return False
        except (TypeError, ValueError, OverflowError):
            return False
    return bool(np.all(absent >= 0.5))


def make_abstract_no_mouth_segment(duration, out_path, frame_count=None):
    """人物を含まない暗い抽象背景を、30fps・正確な枚数で生成する。

    装飾filterが使えないffmpegでも、最後は純黒へ必ず退避する。
    戻り値は出力に成功したか。
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        frames = (max(1, int(frame_count)) if frame_count is not None
                  else _safe_video_frame_count(duration))
    except (TypeError, ValueError, OverflowError):
        frames = _safe_video_frame_count(duration)
    out_path.unlink(missing_ok=True)
    # 真っ黒だと“壊れた動画”に見えるため、ゆっくり動く抽象グラデーションを既定に。
    # 人物・顔・口に見える図形は生成しない(安全性の意味は従来と同じ)。
    grad = ("gradients=s=1280x720:n=3:c0=0x0b1e4a:c1=0x3a0ca3:c2=0x7209b7"
            ":speed=0.04:r=30")
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", grad,
        "-vf", "hue=H=0.12*t,vignette=PI/6,noise=alls=3:allf=t,format=yuv420p",
        "-frames:v", str(frames), *ENC_ARGS, "-an", str(out_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if r.returncode == 0 and _video_has_exact_frames(out_path, frames):
        return True
    out_path.unlink(missing_ok=True)
    base = "color=c=0x05070d:s=1280x720:r=30"
    # gradients非対応ffmpeg向け: 微細な粒子とビネットだけの非人物映像。
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", base,
        "-vf", "noise=alls=4:allf=t,vignette=PI/5,format=yuv420p",
        "-frames:v", str(frames), *ENC_ARGS, "-an", str(out_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if r.returncode == 0 and _video_has_exact_frames(out_path, frames):
        return True
    out_path.unlink(missing_ok=True)
    # 最小構成の純黒。ここでも枚数を固定し、concat時の累積誤差を防ぐ。
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", base,
         "-frames:v", str(frames), *ENC_ARGS, "-an", str(out_path)],
        capture_output=True, text=True, errors="replace")
    return bool(r.returncode == 0 and _video_has_exact_frames(out_path, frames))


def _render_safe_broll_candidate(source, start, frame_count, out_path):
    """候補を正規化して整数フレームで切り出す（まだ採用はしない）。"""
    out_path = Path(out_path)
    out_path.unlink(missing_ok=True)
    frames = max(1, int(frame_count))
    vf = (f"{VF_NORM},tpad=stop_mode=clone:stop_duration=1,"
          f"trim=end_frame={frames},setpts=PTS-STARTPTS")
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{float(start):.6f}",
         "-i", str(source), "-vf", vf, "-frames:v", str(frames),
         *ENC_ARGS, "-an", str(out_path)],
        capture_output=True, text=True, errors="replace")
    return bool(r.returncode == 0 and _video_has_exact_frames(out_path, frames))


def _render_mv_loop_fill(source, out_path, frame_count, start=0.0):
    """MVをループ再生して、指定フレーム数ぴったりの映像を作る。

    MVが必要な長さより短くても抽象背景(紫)へ落とさず、MV映像だけで埋めるため。
    最後のフレームで静止させる tpad と違い、頭から繰り返すので動きが止まらない。
    """
    out_path = Path(out_path)
    out_path.unlink(missing_ok=True)
    frames = max(1, int(frame_count))
    vf = f"{VF_NORM},trim=end_frame={frames},setpts=PTS-STARTPTS"
    try:
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-stream_loop", "-1",
             "-ss", f"{max(0.0, float(start)):.6f}", "-i", str(source),
             "-vf", vf, "-frames:v", str(frames),
             *ENC_ARGS, "-an", str(out_path)],
            capture_output=True, text=True, errors="replace")
    except (Exception, SystemExit):
        return False
    return bool(r.returncode == 0 and _video_has_exact_frames(out_path, frames))


class _SkipSafeBrollScan(Exception):
    """口元なしカットの探索を行わない設定の時に、探索部分を飛ばすための合図。"""


def make_safe_no_mouth_filler_segment(loop_path, duration, out_path, tmp_dir=None,
                                      frame_count=None):
    """口元が一切見えないと全フレームで証明できた映像だけを採用する。

    1) 全編の粗いprofileから候補を探す。
    2) 切り出した候補を全デコードフレームで再解析する。
    3) 全サンプルが明示的 MOUTH_ABSENT の場合だけ採用する。
    解析不能・未検出・閉口・小さい口・旧API・候補なしは抽象/黒背景にする。
    """
    out_path = Path(out_path)
    tmp_dir = Path(tmp_dir) if tmp_dir is not None else out_path.parent
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        frames = (max(1, int(frame_count)) if frame_count is not None
                  else _safe_video_frame_count(duration))
    except (TypeError, ValueError, OverflowError):
        frames = _safe_video_frame_count(duration)
    exact_dur = frames / 30.0

    if not _ALLOW_REAL_SOURCE_SAFE_BROLL:
        print("     🛡️ 絶対安全モード: 実写Bロールを使わず非人物背景へ退避")
        return make_abstract_no_mouth_segment(
            exact_dur, out_path, frame_count=frames)

    try:
        raw_vids = get_loop_videos(loop_path)
    except (Exception, SystemExit):
        raw_vids = None
    vids = []
    for value in (raw_vids or []):
        try:
            source = Path(value)
            if get_duration(source) > exact_dur + 0.10:
                vids.append(source)
        except (Exception, SystemExit):
            continue
    try:
        if FILLER_SHOW_MV_INSTEAD_OF_ABSTRACT and not SAFE_BROLL_SCAN_ENABLED:
            raise _SkipSafeBrollScan()
        import mouth_sync
        picker = getattr(mouth_sync, "pick_no_mouth_mv_time", None)
        if not vids or not callable(picker):
            raise RuntimeError("厳格な口元なし判定APIがありません")

        # 毎回同じカットへ戻らないよう、動画単位で利用位置を記録する。
        for vi, source in enumerate(vids):
            source_dur = get_duration(source)
            profile = mouth_sync.build_mouth_profile(
                str(source), fps=12.0, max_seconds=None)
            if not profile or "mouth_absent" not in profile:
                continue
            cache_key = str(source.resolve())
            avoid = _SAFE_BROLL_USED.setdefault(cache_key, [])
            # 不合格候補もavoidへ加え、同じ誤候補を繰り返さず最大6箇所試す。
            for attempt in range(6):
                start = picker(profile, exact_dur, source_dur,
                               avoid=avoid, avoid_win=max(1.0, exact_dur * 0.35))
                if start is None:
                    break
                start = float(start)
                avoid.append(start)
                candidate = tmp_dir / f"safe_broll_{out_path.stem}_{vi}_{attempt}.mp4"
                if not _render_safe_broll_candidate(source, start, frames, candidate):
                    candidate.unlink(missing_ok=True)
                    continue

                # fpsを十分高く指定するとstep=1になり、元映像の全フレームを検査する。
                # build失敗やlandmarks未検出は mouth_absent にならず、必ず不採用。
                verified = mouth_sync.build_mouth_profile(
                    str(candidate), fps=1000.0, max_seconds=None,
                    use_cache=False)
                if _profile_certifies_no_mouth(verified, expected_frames=frames):
                    shutil.move(str(candidate), str(out_path))
                    if not _video_has_exact_frames(out_path, frames):
                        out_path.unlink(missing_ok=True)
                        continue
                    print(f"     🛡️ 口元なし認証Bロール: {source.name} {start:.2f}秒〜"
                          f"（全{frames}フレーム検査）")
                    return True
                candidate.unlink(missing_ok=True)
    except _SkipSafeBrollScan:
        pass
    except (Exception, SystemExit) as e:
        print(f"     ⚠️ 口元なしBロールを認証できません: {str(e)[:100]}")

    # ★最終手段：認証できる「口元なしカット」がMVに無い場合の見せ方。
    #   FILLER_SHOW_MV_INSTEAD_OF_ABSTRACT=True（既定）なら、抽象背景(紫)ではなく
    #   MV映像そのものを出す。方針：「MVに対応が無い区間（Extendedで足した
    #   イントロ/アウトロ等）は、映像が重複してもいいのでMVを見せたい」。
    #   口が映る可能性はあるが、そこは元々MVと対応が無い＝同期の主張をしない区間。
    #   Falseにすると従来どおり紫の抽象背景へ退避する（未証明の口を一切出さない）。
    if FILLER_SHOW_MV_INSTEAD_OF_ABSTRACT and vids:
        for source in vids:
            try:
                source_dur = get_duration(source) or 0.0
                span = max(0.1, source_dur - exact_dur - 0.05)
                # 毎回同じ絵にならないよう、使用済み記録の数で位置をずらす
                used = len(_SAFE_BROLL_USED.get(str(source.resolve()), []))
                start = float((used * max(3.0, exact_dur * 1.7)) % span)
                if _render_safe_broll_candidate(source, start, frames, out_path):
                    if _video_has_exact_frames(out_path, frames):
                        print(f"     🎬 MVに対応が無い区間はMV映像で埋めます"
                              f"（{source.name} {start:.2f}秒〜）")
                        return True
                    out_path.unlink(missing_ok=True)
            except (Exception, SystemExit):
                continue

    # ★MVが必要な長さより短い等で上の候補に入らなかった場合も、抽象背景には
    #   落とさずMVをループさせて埋める（映像はMVの中からしか出さない方針）。
    if FILLER_SHOW_MV_INSTEAD_OF_ABSTRACT:
        for value in (raw_vids or []):
            try:
                source = Path(value)
                if not source.exists():
                    continue
                if _render_mv_loop_fill(source, out_path, frames):
                    print(f"     🎬 MVをループさせて埋めます（{source.name}）")
                    return True
            except (Exception, SystemExit):
                continue

    print("     🛡️ 使えるMV映像が無いため、非人物の抽象背景へ退避")
    return make_abstract_no_mouth_segment(exact_dur, out_path, frame_count=frames)

def ensure_video_length(video_path, required_dur, loop_path, tmp_dir,
                        safe_no_mouth=False):
    """映像がrequired_durより短ければフィラーを足して延長した新ファイルを返す"""
    vid_dur = get_duration(video_path)
    if vid_dur >= required_dur - 0.05:
        return video_path
    # 不足分+1秒のフィラーを作って後ろに連結
    shortage = required_dur - vid_dur + 1.0
    pad = tmp_dir / f"pad_{video_path.stem}.mp4"
    if safe_no_mouth:
        make_safe_no_mouth_filler_segment(loop_path, shortage, pad, tmp_dir)
    else:
        make_filler_segment(loop_path, shortage, pad, tmp_dir)
    extended = tmp_dir / f"ext_{video_path.stem}.mp4"
    list_file = tmp_dir / f"extlist_{video_path.stem}.txt"
    with open(list_file, "w") as f:
        f.write(f"file '{video_path}'\n")
        f.write(f"file '{pad}'\n")
    run(["ffmpeg","-y","-f","concat","-safe","0",
         "-i",str(list_file),"-c","copy",str(extended)])
    return extended

def make_plain_mv_sync(mv_path, music_path, output_path, tmp_dir,
                       safe_no_mouth=False):
    """
    リップシンクや同期が使えない時の最終フォールバック。
    原曲MVを頭からそのまま流し、音楽の長さに合わせる（短ければループ、長ければカット）。
    2デッキ・カット編集の代わり：関連動画やフェスを使わず、原曲MVだけで作る。
    """
    music_dur = get_audio_duration_accurate(music_path)
    output_path = Path(output_path)
    tmp_dir = Path(tmp_dir)
    output_path.unlink(missing_ok=True)
    expected_frames = _safe_video_frame_count(music_dur)

    def _mux_plain_exact(video_only):
        """古い出力や部分muxを成功扱いせず、曲長の全frame+AVを要求。"""
        output_path.unlink(missing_ok=True)
        run(["ffmpeg", "-y", "-i", str(video_only), "-i", str(music_path),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
             "-c:a", "aac", "-b:a", "320k",
             "-frames:v", str(expected_frames), "-t", f"{music_dur:.3f}",
             "-movflags", "+faststart", str(output_path)])
        if (not _video_has_exact_frames(output_path, expected_frames)
                or not _has_av_streams(output_path)):
            output_path.unlink(missing_ok=True)
            raise RuntimeError("最終安全出力が途中欠け、または音声/映像不足です")
        return True

    if safe_no_mouth:
        # 同期そのものが成立しなかったRemixでは、MVを頭から流すと
        # 合っていない口が必ず露出する。全編を認証済みBロール、無ければ
        # 非人物の抽象背景に固定してから音声を載せる。
        tmp_safe = tmp_dir / "plain_safe_no_mouth.mp4"
        tmp_safe.unlink(missing_ok=True)
        made = make_safe_no_mouth_filler_segment(
            mv_path, expected_frames / 30.0, tmp_safe, tmp_dir,
            frame_count=expected_frames)
        if not made or not _video_has_exact_frames(tmp_safe, expected_frames):
            tmp_safe.unlink(missing_ok=True)
            raise RuntimeError("全編の口元なし安全背景を生成できませんでした")
        try:
            return _mux_plain_exact(tmp_safe)
        finally:
            tmp_safe.unlink(missing_ok=True)
    mv_dur = get_duration(mv_path) if mv_path else 0
    if not mv_path or mv_dur <= 0.5:
        # MVが無い/壊れている → 黒背景で音楽の長さぶん作る（最低限破綻させない）
        tmp_black = tmp_dir / "plain_black.mp4"
        tmp_black.unlink(missing_ok=True)
        if not make_abstract_no_mouth_segment(
                expected_frames / 30.0, tmp_black,
                frame_count=expected_frames):
            raise RuntimeError("黒背景を予定フレーム数で生成できませんでした")
        try:
            return _mux_plain_exact(tmp_black)
        finally:
            tmp_black.unlink(missing_ok=True)
    tmp_video = tmp_dir / "plain_mv_tmp.mp4"
    tmp_video.unlink(missing_ok=True)
    # MVが音楽より短ければループ回数を計算（+1で余裕）
    loops = max(0, int(music_dur / mv_dur) + 1)
    vf = (f"{VF_NORM},tpad=stop_mode=clone:stop_duration=1,"
          f"trim=end_frame={expected_frames},setpts=PTS-STARTPTS")
    run(["ffmpeg","-y","-stream_loop",str(loops),"-i",str(mv_path),
         "-vf",vf,*ENC_ARGS,"-an", "-frames:v", str(expected_frames),
         str(tmp_video)])
    if not _video_has_exact_frames(tmp_video, expected_frames):
        tmp_video.unlink(missing_ok=True)
        raise RuntimeError("MVフォールバック映像が途中欠けです")
    # 音声を載せて正確な長さにカット
    try:
        return _mux_plain_exact(tmp_video)
    finally:
        tmp_video.unlink(missing_ok=True)


def make_loop_only(loop_path, music_path, output_path):
    music_dur = get_audio_duration_accurate(music_path)
    tmp_video = output_path.parent / "loop_only_tmp.mp4"
    # 音声より2秒長く作る → 最終-tで正確に音声の長さにカット
    make_filler_segment(loop_path, music_dur + 2.0, tmp_video)
    run(["ffmpeg","-y",
         "-i",str(tmp_video),"-i",str(music_path),
         "-map","0:v:0","-map","1:a:0",
         "-c:v","copy","-c:a","aac","-b:a","320k",
         "-t",f"{music_dur:.3f}","-movflags","+faststart",
         str(output_path)])
    tmp_video.unlink(missing_ok=True)

def make_loop_segment(loop_path, duration, out_path):
    make_filler_segment(loop_path, duration, out_path)

def concat_segments(segments, out_path, tmp_dir):
    list_file = tmp_dir / "concat_list.txt"
    with open(list_file, "w") as f:
        for seg in segments:
            f.write(f"file '{seg}'\n")
    run(["ffmpeg","-y","-f","concat","-safe","0",
         "-i",str(list_file),"-c","copy",str(out_path)])

CONFIDENCE_THRESHOLD = 0.35

def fit_to_size(video_path, music_path, target_mb, tmp_dir, audio_cap_kbps=320):
    """
    完成MP4を target_mb 以内に収める。
    audio_cap_kbps=None のとき：音声は元のまま（音質最優先・従来動作）
    audio_cap_kbps=320 のとき ：元が320kbps超（WAV/FLAC等）なら320kbpsに変換し、
                                 浮いた容量を映像に回す（画質優先）。
                                 元が320kbps以下なら、そのままコピー（無劣化）。
    映像ビットレートで最終調整する。既に収まっていれば何もしない。
    """
    try:
        cur = video_path.stat().st_size / (1024*1024)
    except Exception:
        return video_path
    if cur <= target_mb:
        return video_path  # 既に収まってる

    dur = get_duration(video_path)
    if dur <= 0:
        return video_path

    # 音声のビットレートを取得
    src_abr_kbps = 320  # 取得失敗時の保守的な見積り
    try:
        r = subprocess.run(["ffprobe","-v","quiet","-select_streams","a:0",
            "-show_entries","stream=bit_rate","-of","default=noprint_wrappers=1:nokey=1",
            str(video_path)], capture_output=True, text=True, errors="replace")
        v = r.stdout.strip()
        if v.isdigit() and int(v) > 0:
            src_abr_kbps = int(v) / 1000
    except Exception:
        pass

    # --- 音声の扱いを決める ---
    #   audio_cap_kbps=None → 常に元のままコピー（音質最優先）
    #   元が上限以下         → コピー（無劣化）
    #   元が上限超(WAV等)    → 上限kbpsのAACに変換し、浮いた分を映像へ
    if audio_cap_kbps and src_abr_kbps > audio_cap_kbps + 1:
        abr_kbps  = float(audio_cap_kbps)
        audio_args = ["-c:a", "aac", "-b:a", f"{audio_cap_kbps}k"]
        audio_note = f"音声 {src_abr_kbps:.0f}→{audio_cap_kbps}kbps に変換して画質を確保"
    else:
        abr_kbps  = src_abr_kbps
        audio_args = ["-c:a", "copy"]
        audio_note = "音声は元のまま維持"

    # 使える総ビット量から映像ビットレートを逆算
    #   目標サイズ(bits) = target_mb * 8 * 1024 * 1024
    #   映像bps = 総bps - 音声bps、コンテナ余裕として95%に抑える
    target_bits = target_mb * 8 * 1024 * 1024 * 0.95
    total_kbps = target_bits / dur / 1000
    video_kbps = total_kbps - abr_kbps
    if video_kbps < 150:
        video_kbps = 150  # 最低画質の下限（これ以下は見るに耐えない）

    print(f"  📦 {cur:.0f}MB → {target_mb}MB以内に圧縮中（映像 {video_kbps:.0f}kbps・{audio_note}）...")
    out = tmp_dir / ("fit_" + video_path.name)
    # 2パスエンコードで目標ビットレートを正確に当てる
    passlog = tmp_dir / "ff2pass"
    # 1パス目（解析）
    subprocess.run(["ffmpeg","-y","-i",str(video_path),
        "-c:v","libx264","-b:v",f"{video_kbps:.0f}k","-pass","1",
        "-passlogfile",str(passlog),"-an","-f","mp4","-preset","medium",
        "/dev/null"], capture_output=True)
    # 2パス目（音声は上の方針に従う）
    r = subprocess.run(["ffmpeg","-y","-i",str(video_path),
        "-c:v","libx264","-b:v",f"{video_kbps:.0f}k","-pass","2",
        "-passlogfile",str(passlog)] + audio_args + ["-pix_fmt","yuv420p",
        "-movflags","+faststart","-preset","medium",str(out)], capture_output=True)
    # passログ掃除
    for p in tmp_dir.glob("ff2pass*"):
        p.unlink(missing_ok=True)
    if out.exists() and out.stat().st_size > 0:
        newmb = out.stat().st_size/(1024*1024)
        print(f"     ✅ {newmb:.0f}MB に収まりました")
        return out
    return video_path

def dtw_align_video(remix_audio_path, source_video_path, out_path, tmp_dir):
    """
    DTW（動的時間伸縮法）で、テンポの違う原曲映像をRemix音源に同期させる。
    速度は変えず、ビート区間ごとに原曲映像の対応箇所を切り出して並べる（カット編集）。
    成功なら out_path を返す。DTWが使えない/対応が悪い場合は None。
    """
    try:
        import librosa
    except Exception:
        return None

    import numpy as _np
    try:
        sr = 22050
        y_remix, _ = librosa.load(str(remix_audio_path), sr=sr)
        y_src,   _ = librosa.load(str(source_video_path), sr=sr)
        if len(y_remix) < sr*5 or len(y_src) < sr*5:
            return None

        # ビート検出
        _, beats_r = librosa.beat.beat_track(y=y_remix, sr=sr)
        _, beats_s = librosa.beat.beat_track(y=y_src,   sr=sr)
        if len(beats_r) < 8 or len(beats_s) < 8:
            return None

        # ビート同期クロマ（chroma_stft=高速。精度はcqtとほぼ同等）
        chroma_r = librosa.feature.chroma_stft(y=y_remix, sr=sr)
        chroma_s = librosa.feature.chroma_stft(y=y_src,   sr=sr)
        cr = librosa.util.sync(chroma_r, beats_r, aggregate=_np.median)
        cs = librosa.util.sync(chroma_s, beats_s, aggregate=_np.median)

        # DTW（librosaのC実装。Sakoe-Chiba band で高速化&暴走防止）
        # コスト行列はクロマ間のコサイン距離
        D, wp = librosa.sequence.dtw(X=cr, Y=cs, metric='cosine',
                                     global_constraints=True, band_rad=0.25)
        # wp は (remix_beat_idx, src_beat_idx) の配列（逆順）
        wp = wp[::-1]
        norm = float(D[-1, -1]) / max(len(wp), 1)
        if norm > 0.6:   # 対応が悪すぎ（別曲）
            return None

        beat_times_r = librosa.frames_to_time(beats_r, sr=sr)
        beat_times_s = librosa.frames_to_time(beats_s, sr=sr)
        r2s = {}
        for ri, si in wp:
            r2s.setdefault(int(ri), []).append(int(si))

        src_dur = get_duration(source_video_path)
        n_r = len(beats_r)

        pieces = []; pidx = 0; bi = 0
        STEP = 8  # 8ビート(≒2小節)ごとにカット（カット数を抑えて高速化）
        while bi < n_r - 1:
            r_start = beat_times_r[bi]
            r_end_i = min(bi + STEP, n_r - 1)
            r_end = beat_times_r[r_end_i]
            seg_dur = r_end - r_start
            if seg_dur < 0.2:
                bi = r_end_i; continue
            if bi in r2s:
                si = int(_np.median(r2s[bi]))
            else:
                si = min(int(bi * len(beats_s) / n_r), len(beats_s)-1)
            src_start = beat_times_s[min(si, len(beats_s)-1)]
            if src_start + seg_dur > src_dur:
                src_start = max(0, src_dur - seg_dur)
            piece = tmp_dir / f"dtw_piece_{pidx:04d}.mp4"
            # -ss を入力前に置く=高速シーク。エンコードはfast/crf20で軽く
            run(["ffmpeg","-y","-ss",f"{src_start:.3f}","-i",str(source_video_path),
                 "-t",f"{seg_dur:.3f}","-an",
                 "-vf","scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=30,setsar=1",
                 "-c:v","libx264","-preset","ultrafast","-crf","20","-pix_fmt","yuv420p",
                 "-video_track_timescale","15360",str(piece)])
            if piece.exists() and piece.stat().st_size > 0:
                pieces.append(piece); pidx += 1
            bi = r_end_i

        if not pieces:
            return None
        listf = tmp_dir / "dtw_concat.txt"
        with open(listf, "w") as f:
            for p in pieces:
                f.write(f"file '{p}'\n")
        concat = tmp_dir / "dtw_video.mp4"
        run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(listf),
             "-c","copy",str(concat)])
        for p in pieces:
            p.unlink(missing_ok=True)
        if concat.exists() and concat.stat().st_size > 0:
            return concat
        return None
    except Exception as e:
        print(f"     ⚠️  DTW同期失敗: {e}")
        return None

def remix_tempo_close_to_mv(music_path, video_path, music_dur, vid_dur, tol=0.03):
    """
    RemixとMVのBPMを軽く検出して、テンポがほぼ同じか判定する（Demucs不要・軽量）。
    近ければ True（=普通のMV同期で合う＝リップシンク不要）。
    BPMはオクターブ違い（2倍/半分）を吸収して比較する。
    """
    try:
        import librosa
        sr = 11025  # wav_to_array_path のデフォルトサンプルレート
        ar = wav_to_array_path(music_path, sr=sr, duration=min(music_dur, 90))
        ao = wav_to_array_path(video_path, sr=sr, duration=min(vid_dur, 90))
        ar = np.asarray(ar, dtype=np.float32)
        ao = np.asarray(ao, dtype=np.float32)
        if ar.size < sr or ao.size < sr:
            return False, 0.0, 0.0
        br, _ = librosa.beat.beat_track(y=ar, sr=sr)
        bo, _ = librosa.beat.beat_track(y=ao, sr=sr)
        br = float(br) if np.ndim(br) == 0 else float(br[0])
        bo = float(bo) if np.ndim(bo) == 0 else float(bo[0])
        if br <= 0 or bo <= 0:
            return False, br, bo
        # オクターブ違いを吸収（比を0.67〜1.5に収める）
        ratio = br / bo
        while ratio > 1.5: ratio /= 2
        while ratio < 0.67: ratio *= 2
        is_close = abs(ratio - 1.0) <= tol
        return is_close, br, bo
    except Exception:
        return False, 0.0, 0.0


# リップシンク（Pro失敗後のボーカル分離フォールバック）で、fail-closedの
# 厳格判定を課すか。
#   False（既定）: 元祖版と同じ緩い判定。信頼度0.45で口パクを採用し、Remixでも
#                  「口が合う区間」は積極的に口パクする（Cake by the Ocean等の
#                  別アレンジで前半が口パクできていた挙動を復元）。
#   True         : fail-closed最厳格。Demucs必須・信頼度0.62・全フレーム視覚証明。
#                  未証明の口を一切出さない代わり、合う区間まで安全側に潰しやすい。
_STRICT_FAIL_CLOSED_LIPSYNC = False


def _try_vocal_lipsync(music_path, video_path, output_path, tmp_dir, music_dur):
    """まず Pro版エンジン（HuBERT中間層＋subseq DTW＋Viterbi全体経路）で同期を試す。
    Pro版が未導入/失敗なら、従来のボーカル分離リップシンク（doc12）へフォールバック。
    成功で True、最終的に失敗で False（呼び出し側で別法へ）。"""
    # --- Pro版エンジンを優先（口パクだけ高精度に差し替え。他機能は本体のまま）---
    try:
        import lipsync_pro
        print("  🧠 高精度リップシンク(Pro: HuBERT層9＋subseq DTW＋Viterbi経路)で同期...")
        if lipsync_pro.process(str(music_path), str(video_path), str(output_path),
                               use_hubert=True, placement="equal", sync_offset_ms="auto"):
            return True
        print("  ⚠️ Pro同期が完走せず → 従来方式へフォールバック")
    except Exception as e:
        print(f"  ⚠️ Pro同期で例外 → 従来方式へフォールバック: {e}")
    # --- フォールバック: 従来(doc12)のボーカル分離リップシンク ---
    #   _STRICT_FAIL_CLOSED_LIPSYNC=False（既定）では元祖版と同じく、フィラーに
    #   MV映像を使い(make_filler_segment)、緩い信頼度で口パクを採用する。
    #   これにより別アレンジRemixでも「口が合う区間」は口パクされる。
    try:
        import vocal_sync
        if _STRICT_FAIL_CLOSED_LIPSYNC:
            return bool(vocal_sync.make_vocal_lipsync_remix(
                music_path, video_path, output_path, tmp_dir, music_dur,
                filler_cb=lambda d, o, frames=None: make_safe_no_mouth_filler_segment(
                    video_path, d, o, tmp_dir, frame_count=frames),
                strict_fail_closed=True))
        return bool(vocal_sync.make_vocal_lipsync_remix(
            music_path, video_path, output_path, tmp_dir, music_dur,
            filler_cb=lambda d, o, frames=None: make_filler_segment(
                video_path, d, o, tmp_dir, frame_count=frames),
            strict_fail_closed=False))
    except Exception as e:
        print(f"  ⚠️ ボーカル分離リップシンクで例外: {e}")
        return False


# 生波形で正確に当たる区間はそのまま使い、後半の連続した弱区間だけを
# Proへ渡す。数秒の無声/トランジションまで重いPro処理に回さないための下限。
HYBRID_PRO_MIN_WEAK_SEC = 6.0
HYBRID_PRO_LATE_FRAC = 0.35
HYBRID_PRO_MIN_LATE_OVERLAP_SEC = 4.0
HYBRID_PRO_CONTEXT_SEC = 4.0
HYBRID_PRO_OUTPUT_FPS = 30.0


def _should_use_pro_for_weak_segment(start, end, music_dur, is_remix, same_source,
                                     min_duration=HYBRID_PRO_MIN_WEAK_SEC,
                                     late_frac=HYBRID_PRO_LATE_FRAC,
                                     min_late_overlap=HYBRID_PRO_MIN_LATE_OVERLAP_SEC):
    """波形でNoneになった区間を局所Pro同期へ渡すかの純粋判定。

    「前半の一部が強一致した」ことだけで曲全体をsame_sourceとした場合でも、
    後半側に食い込む長い弱区間はフィラーにせずProで再解析する。
    短い会話/無声/トランジションは従来どおりフィラーに残す。
    """
    if not (is_remix and same_source):
        return False
    try:
        start = max(0.0, float(start))
        end = max(start, float(end))
        music_dur = max(0.0, float(music_dur))
        min_duration = max(0.0, float(min_duration))
        late_frac = min(1.0, max(0.0, float(late_frac)))
        min_late_overlap = max(0.0, float(min_late_overlap))
    except (TypeError, ValueError):
        return False
    duration = end - start
    if music_dur <= 0.0 or duration < min_duration:
        return False
    late_start = music_dur * late_frac
    late_overlap = max(0.0, end - max(start, late_start))
    # 6秒未満の短い区間は上で除外。長い区間は後半側に最低4秒あれば対象。
    return late_overlap >= min(min_late_overlap, duration)


def _hybrid_segment_frame_count(start, end, fps=HYBRID_PRO_OUTPUT_FPS):
    """曲全体の時刻境界から、この区間が担当するフレーム数を返す。

    `round((end-start)*fps)` を区間ごとに繰り返すと、小数フレームの
    丸め誤差が連結回数分積み上がる。始点/終点を同じ全体時間軸上で
    丸め、その差を取れば隣接区間の端数が相殺される。
    """
    try:
        start = max(0.0, float(start))
        end = max(start, float(end))
        fps = float(fps)
    except (TypeError, ValueError):
        return 0
    if fps <= 0.0:
        return 0
    return max(0, int(round(end * fps)) - int(round(start * fps)))


def _hybrid_exact_frame_filter(base_filter, frame_count):
    """不足時は最終画を補い、区間を指定整数フレームへ固定する。"""
    frames = max(1, int(frame_count))
    return (f"{base_filter},tpad=stop_mode=clone:stop_duration=1.0,"
            f"trim=end_frame={frames},setpts=PTS-STARTPTS")


def _try_pro_lipsync_segment(music_path, video_path, output_path, tmp_dir,
                              start, end, music_dur,
                              context_sec=HYBRID_PRO_CONTEXT_SEC):
    """生波形で合わなかった1区間だけをProで再解析する。

    境界直前直後の歌詞/発音文脈を失わないよう前後数秒を付けてPro処理し、
    成功した映像の中央部分だけを正確なフレーム数で取り出す。
    Proの品質ゲートが不合格/未導入/例外ならFalseで従来フィラーへ戻す。
    """
    try:
        start = max(0.0, float(start))
        end = min(max(start, float(end)), float(music_dur))
        duration = end - start
        if duration < 0.2:
            return False
        context_sec = max(0.0, float(context_sec))
        clip_start = max(0.0, start - context_sec)
        clip_end = min(float(music_dur), end + context_sec)
        clip_duration = clip_end - clip_start
        trim_start = start - clip_start
        if clip_duration < 1.0:
            return False

        tmp_dir = Path(tmp_dir)
        tag = Path(output_path).stem
        clip_audio = tmp_dir / f"{tag}_pro_context.wav"
        pro_mux = tmp_dir / f"{tag}_pro_context.mp4"

        # -ssを入力後に置き、MP3/AACでも区間頭の発音を正確にデコードする。
        cut = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(music_path),
             "-ss", f"{clip_start:.3f}", "-t", f"{clip_duration:.3f}",
             "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le",
             str(clip_audio)],
            capture_output=True, text=True, errors="replace")
        if (cut.returncode != 0 or not clip_audio.exists()
                or clip_audio.stat().st_size <= 44):
            print(f"  ⚠️ 局所Pro用の音声切り出しに失敗 "
                  f"（曲 {start:.1f}〜{end:.1f}秒）")
            return False

        import lipsync_pro
        print(f"  🧠 後半の弱区間 {start:.1f}〜{end:.1f}秒を局所Pro同期"
              f"（前後文脈 {context_sec:.0f}秒付き）...")
        ok = bool(lipsync_pro.process(
            str(clip_audio), str(video_path), str(pro_mux),
            use_hubert=True, placement="equal", sync_offset_ms="auto"))
        if (not ok or not pro_mux.exists() or pro_mux.stat().st_size <= 0):
            print(f"  ↪︎ 局所Proの信頼度不足 → この区間は口元なし映像へ退避")
            return False

        # Pro出力には切り出し音声も入る。後段のvideo-only連結と
        # ストリーム構成を揃えるため音声を外し、不足時は最終フレームで埋める。
        # 区間長を個別に丸めず、曲全体の開始/終了境界の差を使う。
        # これにより小数フレームの丸め誤差が区間連結ごとに蓄積しない。
        target_frames = max(1, _hybrid_segment_frame_count(start, end))
        # -ssとtrim=end_frameを併用すると、trimのフレーム番号が
        # コンテキスト先頭から数えられ、前文脈分だけ出力が短くなる。
        # 開始トリムもfilter内で行い、一度PTSをゼロに戻してから枚数を固定する。
        vf = (f"{VF_NORM},trim=start={trim_start:.6f},setpts=PTS-STARTPTS,"
              f"tpad=stop_mode=clone:stop_duration={duration + 1.0:.3f},"
              f"trim=end_frame={target_frames},setpts=PTS-STARTPTS")
        render = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(pro_mux),
             "-vf", vf, *ENC_ARGS,
             "-an", "-frames:v", str(target_frames), str(output_path)],
            capture_output=True, text=True, errors="replace")
        if (render.returncode != 0
                or not _video_has_exact_frames(output_path, target_frames)):
            print(f"  ⚠️ 局所Pro映像の取り出しに失敗 "
                  f"（曲 {start:.1f}〜{end:.1f}秒）")
            return False
        print(f"  ✅ 局所Pro採用: 曲 {start:.1f}〜{end:.1f}秒"
              f"（{target_frames}フレーム）")
        return True
    except (Exception, SystemExit) as e:
        print(f"  ⚠️ 局所Proで例外 → 口元なし映像へ退避: {e}")
        return False


def _remix_with_lipsync(music_path, video_path, chosen_url, loop_path, output_path, tmp_dir, music_dur):
    """
    Remix経路: まず Demucs ボーカル分離でリップシンク同期を試し、
    成功すればそれを採用。素材不足/分離不可/一致不足なら、未同期の口を
    見せず、認証済み口元なしBロールまたは非人物背景だけで仕上げる。
    """
    if _try_vocal_lipsync(music_path, video_path, output_path, tmp_dir, music_dur):
        return
    print(f"  → リップシンク不可 → 口元なし映像だけで安全側に仕上げます")
    make_plain_mv_sync(video_path, music_path, output_path, tmp_dir,
                       safe_no_mouth=True)


STRAIGHT_MODE = False   # 診断用。絶対安全ポリシー下では人物MVを直接表示しない。
# ファイル名や伴奏波形だけでは発音時刻を証明できない。人物の口元を出すには
# Pro/strict Demucsのclean-vocal timing proofを必須にする。
# 同期の順序ポリシー。
#   False（既定）: 波形同期ファースト。まず生波形でMV対応箇所を探して合わせ、
#                  波形が揃わない時だけボーカル・リップシンクへ切り替える（元祖版の順序）。
#                  波形経路にも clean-vocal 無声マスク・安全境界拡張・弱区間の局所Pro
#                  という後付けの安全機構は効いたまま。
#   True         : 発音証明ファースト。波形を配置に使わず、clean-vocal の全編検証を
#                  通った時だけ人物を表示する最厳格モード（証明不能なら全編口元なし）。
REQUIRE_VOCAL_PROOF_FOR_VISIBLE_FACES = False

# 配置の根拠が取れたプラン（波形一致／クロマ一致／音内容アラインの連続ラン）に対して、
# さらに clean vocal 無声マスクと安全境界拡張を掛けるか。
#   False（既定）: 元祖版どおり、確定したプランをそのまま流す。
#                  マスクは連続配置を細切れにし（実測 6区間→12区間）、
#                  末尾ズレの内部伸縮補正まで無効化して品質を落とすため。
#   True         : 別マスター推定の配置にもfail-closedの追加検証を掛ける最厳格動作。
# ※どちらでも「配置の根拠がまったく取れない場合はリップシンク→口元なし安全側」
#   という退避経路は共通で、そこではfail-closed一式がフル装備で働く。
STRICT_MASK_FOR_ESTIMATED_PLACEMENT = False


def _wf_best_pos(m, video_audio, sr):
    """音楽チャンク m が MV波形のどこに当たるかを、生波形の正規化相互相関(NCC)で
    全域から一意に探す（単調制約なし）。同一録音なら繰り返しサビでも"そのテイク"を指す。
    戻り: (mv秒, conf 0..1)。"""
    L = len(m)
    if L < int(sr * 0.4) or len(video_audio) < L + 2:
        return 0.0, 0.0
    v = video_audio
    c = correlate(v, m, mode='valid', method='fft')        # len = len(v)-L+1
    v2 = v.astype(np.float64) ** 2
    csum = np.concatenate(([0.0], np.cumsum(v2)))
    e_v = csum[L:] - csum[:len(csum) - L]                   # 各窓のエネルギー
    e_m = float((m.astype(np.float64) ** 2).sum())
    n = min(len(c), len(e_v))
    # 分母の床上げ：窓がクエリより静かな所(クレジット/フェード等)で比が水増しされて
    # 誤って勝つのを防ぐ。窓エネルギーをクエリ側で下限クリップ → ncc は必ず ≤1。
    denom = np.sqrt(np.maximum(e_v[:n], e_m) * max(e_m, 1e-12)) + 1e-9
    ncc = c[:n] / denom
    # ★2026-12-18 音全体の極性（上下）が反転している音源でも一致させる。
    #   片方だけ反転なら wav_to_array_path が直すが、左右とも反転していると
    #   同じ録音でも相関が -1 になり、プラス側の最大だけ見ていると 0点になる
    #   （実例の疑い: Money Money。同じ版なのに波形p80=0.12・強一致0%）。
    #   無関係な音どうしならプラスもマイナスも同じくらい小さいので、絶対値で見ても
    #   誤一致は増えない。
    a = np.abs(ncc)
    p = int(np.argmax(a))
    return p / sr, float(a[p])


def waveform_track_plan(music_audio, video_audio, sr, music_dur, vid_dur,
                        win=4.0, hop=2.0, match_th=0.60, jump_tol=0.5,
                        strong=0.82, interpolate_single_gap=True):
    """全編を hop秒ごとに区切り、各窓の【絶対ベスト】MV位置を生波形NCCで実測（単調制約なし）。
    ・conf>=match_th の窓 → 波形が指すMV位置に配置（連続はまとめ、飛びでカット）
    ・conf<match_th の窓 → MVに無い区間（追加イントロ/つなぎ/SE）とみなしフィラー(None)
      （孤立した1窓だけの落ち込みは等速予測で補間してフィラー断片化を防ぐ）
    同一音源判定は「合う所がどれだけ強いか」で行う。戻り:
      (seg_plan[(s,e,mv|None)], conf列, score{p80, strong_frac, match_ratio})"""
    pts = []
    t = 0.0
    while t < music_dur - 0.05:
        e = min(music_dur, t + win)
        m = music_audio[int(t * sr):int(e * sr)]
        pos, conf = _wf_best_pos(m, video_audio, sr)
        pts.append([t, min(t + hop, music_dur), pos, conf])
        t += hop
    if not pts:
        return [], [], {"p80": 0.0, "strong_frac": 0.0, "match_ratio": 0.0}
    # ★最後の窓は必ず曲の終わりまで担当させる。
    #   上のループは「残り0.05秒未満」の端を窓にしないため、曲長が hop の倍数を
    #   わずかに超える曲（例: 70.034秒）では最後の0.034秒がプランから抜け、
    #   後段の総フレーム数チェックで1枚足りず「全編を安全背景へ置換」になっていた
    #   （実例: 2026-08-09 Deja Vu 5520/5521 frames、言った!!(Remix) 2100/2101）。
    pts[-1][1] = float(music_dur)
    confs = np.array([p[3] for p in pts], dtype=float)
    N = len(pts)
    p80 = float(np.percentile(confs, 80))
    strong_frac = float(np.mean(confs >= strong))
    match_ratio = float(np.mean(confs >= match_th))
    score = {"p80": p80, "strong_frac": strong_frac, "match_ratio": match_ratio}

    # 原曲/Editでは孤立した1窓の落ち込みを補間できる。Remixはその2秒が
    # 構成差や別ボーカルである可能性があるため、呼び出し側で無効化して
    # 口元なし映像へ送る。
    if interpolate_single_gap:
        for i in range(1, N - 1):
            if (pts[i][3] < match_th and pts[i - 1][3] >= match_th
                    and pts[i + 1][3] >= match_th):
                pts[i][2] = pts[i - 1][2] + (pts[i][0] - pts[i - 1][0])
                pts[i][3] = match_th

    # セグメント構築：弱窓の連続=フィラー(None)、マッチ窓=波形位置（飛びでカット）
    def _clamp(x): return max(0.0, min(x, max(0.1, vid_dur - 0.1)))
    seg_plan = []
    i = 0
    while i < N:
        if pts[i][3] < match_th:
            s0 = pts[i][0]; e0 = pts[i][1]
            while i < N and pts[i][3] < match_th:
                e0 = pts[i][1]; i += 1
            seg_plan.append((s0, e0, None))            # MVに無い区間 → フィラー
        else:
            cs, ce, cmv = pts[i][0], pts[i][1], pts[i][2]
            last_t, last_mv = pts[i][0], pts[i][2]
            i += 1
            while i < N and pts[i][3] >= match_th:
                t0, t1, mv, _c = pts[i]
                expected = last_mv + (t0 - last_t)
                if abs(mv - expected) <= jump_tol:     # 連続 → 延長
                    ce = t1; last_t, last_mv = t0, mv; i += 1
                else:
                    break                              # 波形が飛ぶ → カット
            seg_plan.append((cs, ce, _clamp(cmv)))
    return seg_plan, confs, score


def bridge_constant_offset(seg_plan, music_dur, vid_dur, tol=0.25,
                           min_agree_sec=20.0, min_agree_frac=0.60,
                           min_agree_segs=1, verbose=True):
    """採用区間のズレが全部同じなら、間のフィラーを同じズレで埋め直す。

    なぜ必要か（実例: 「君セン! (OGATA Edit)」）:
      波形プランはMV採用区間を13個出し、そのズレは**13個すべて -9.1秒**
      （標準偏差 0.0000秒）だった。つまり「MVの頭に9.1秒足しただけのEdit」で、
      本来は1区間で通せる。ところが窓ごとのNCCが match_th(0.60) を下回った
      所（静かな部分・間奏・SE）が「MVに無い区間」と判定され、
      フィラーが13個・計119.5秒＝曲の46%も発生した。
      さらに悪いことに、そのフィラーは「認証できる口元なしカットが無い」ため
      **MVの0.00秒から**で埋められ、曲中に13回もMVの冒頭が差し込まれる。

      しかしその12個の穴は、同じ -9.1秒で引くとMVの未使用部分に
      ぴったり収まる（穴の長さ＝MV側の空き長さが毎回完全一致）。
      つまり「MVに無い」のではなく「NCCが弱かっただけ」。

    安全性について:
      これは波形で確認できなかった窓にMV映像（＝人物の口）を出す処理なので、
      fail-closed方針に反するように見える。だが現状その穴は結局
      「MVの0.00秒から」で埋められており、同じ量の口を**間違った時刻で**
      出している。同じズレで埋める方が、出す口の量は変わらず時刻が正しい。
      そのうえで同一音源確定（same_source）の曲にだけ適用し、
      ・ズレが一致する採用区間が3本以上
      ・一致分が「20秒以上」かつ「採用区間全体の60%以上」
      を満たす時だけ動かす。1本でもズレが違う構成なら何もしない。
    """
    try:
        segs = [(float(s), float(e), None if mv is None else float(mv))
                for s, e, mv in (seg_plan or []) if float(e) > float(s)]
    except (TypeError, ValueError, OverflowError):
        return list(seg_plan or []), None
    if not segs:
        return list(seg_plan or []), None
    try:
        music_dur = float(music_dur); vid_dur = float(vid_dur)
    except (TypeError, ValueError):
        return segs, None
    if not (music_dur > 0.0 and vid_dur > 0.0):
        return segs, None

    mapped = [(s, e, mv) for s, e, mv in segs if mv is not None]
    if len(mapped) < min_agree_segs:
        return segs, None
    # 支配的なズレ = 採用秒数で重み付けした中央値
    offs = sorted(((mv - s), (e - s)) for s, e, mv in mapped)
    total_w = sum(w for _, w in offs)
    acc, dom = 0.0, offs[len(offs) // 2][0]
    for o, w in offs:
        acc += w
        if acc >= total_w / 2.0:
            dom = o
            break
    agree = [(s, e, mv) for s, e, mv in mapped if abs((mv - s) - dom) <= tol]
    agree_sec = sum(e - s for s, e, _ in agree)
    global_ok = not (len(agree) < min_agree_segs or agree_sec < min_agree_sec
                     or total_w <= 0.0 or (agree_sec / total_w) < min_agree_frac)

    # ★埋めるのは「隣の採用区間が支配的なズレと同じ」穴だけ。
    #   採用区間が1本だけの曲（全編1区間＋曲の最後の1〜2秒だけ穴）でも動かすために
    #   必要本数を1に下げた代わりに、この条件で範囲を絞る。
    #   実例: 2026-11-09「浮世CROSSING」は強一致率99%・全編 MVの2.2秒〜 の1区間なのに、
    #   最後の2.1秒（フェードアウトで波形が弱い）だけ穴になり、そこにMVの
    #   0.00秒（冒頭）が差し込まれていた。同じズレで続ければMVの続きがそのまま流れる。
    #   隣がズレの違う区間（＝そこで構成が変わっている）なら、従来どおり触らない。
    def _agrees(seg):
        return seg[2] is not None and abs((seg[2] - seg[0]) - dom) <= tol
    filled = 0.0
    out = []
    for _i, (s, e, mv) in enumerate(segs):
        if mv is not None:
            out.append((s, e, mv)); continue
        _prev = segs[_i - 1] if _i > 0 else None
        _next = segs[_i + 1] if _i + 1 < len(segs) else None
        _nb = [x for x in (_prev, _next) if x is not None and x[2] is not None]
        fill = None
        if global_ok and _nb and all(_agrees(x) for x in _nb):
            fill = dom
        elif (len(_nb) == 2
              and abs((_prev[2] - _prev[0]) - (_next[2] - _next[0])) <= tol
              and (_prev[1] - _prev[0]) >= 8.0 and (_next[1] - _next[0]) >= 8.0):
            # ★穴の両隣が互いに同じズレなら、曲全体の多数派でなくても埋める。
            #   両隣が同じズレ ＝ 穴の間に曲もMVも同じ秒数だけ進んでいるので、
            #   その間のMVがこの区間の映像。全体で6割という条件は、
            #   構成が途中で一度変わる曲だと届かないことがある。
            #   実例: 2026-11-16 TRIPPIN（anc）。曲136〜180秒の穴の両隣がどちらも
            #   ズレ−21.8秒（穴44秒＝MV側の空き44秒）なのに、前半が別のズレだったため
            #   一致が全体の58.5%で条件に届かず、44秒ぶんMVの冒頭が流れていた。
            fill = _prev[2] - _prev[0]
        if fill is None:
            out.append((s, e, None)); continue
        # この穴を fill のズレで埋められるか（MVに素材がある範囲だけ）
        a = max(s, -fill)                      # mv >= 0 になる music 開始
        b = min(e, max(0.0, vid_dur - fill))   # mv+長さ <= vid_dur になる music 終了
        if b - a < 0.5:
            out.append((s, e, None)); continue
        if a - s > 0.05:
            out.append((s, a, None))
        out.append((a, b, a + fill))
        filled += b - a
        if e - b > 0.05:
            out.append((b, e, None))
    if filled <= 0.05:
        return segs, None

    # つながった採用区間を1本にまとめる（ログが27区間→数区間になる）
    merged = []
    for s, e, mv in out:
        if merged:
            ps, pe, pmv = merged[-1]
            if (mv is not None and pmv is not None and abs(s - pe) <= 0.05
                    and abs((pmv + (pe - ps)) - mv) <= 0.05):
                merged[-1] = (ps, e, pmv); continue
            if mv is None and pmv is None and abs(s - pe) <= 0.05:
                merged[-1] = (ps, e, None); continue
        merged.append((s, e, mv))
    if verbose:
        print(f"  🧩 穴の隣の区間と同じズレでMVの続きを流します"
              f"（フィラー {filled:.1f}秒ぶんをMV映像に復帰 / {len(segs)}区間→{len(merged)}区間）")
    return merged, dom


def merge_drifting_runs(seg_plan, slopes=None, tol=1.0, max_lead=20.0):
    """音内容アラインの細切れ区間を、ズレがほぼ一定なら1本につなぐ。

    なぜ必要か（実例: 2026-11-29「小さな恋のうた」MVだけ別録音・5%遅い）:
      テンポ補正後のズレは曲全体で +1.8〜+3.2秒とほぼ一定なのに、0.1〜0.4秒の
      揺れごとに区間が切れて22区間になり、映像がガタガタ切り替わった。
      別録音は歌い手の揺れがあるので、細かく追うより1本で流して、
      全体のズレは区間末尾への微伸縮（既存の🩹処理）で吸収した方が自然。
    つながないもの:
      ・区間の中でMVの速さが等倍と違うと実測された区間（例: 磁石。MVに場面が
        足されていて、区間の変わり目でだけ数秒飛ぶ＝その飛びは正しい）
      ・ズレが tol 秒より大きく変わる所（本物の構成違い）
    冒頭の扱い:
      曲の頭の短い区間（max_lead秒以内）が本筋と違う所を指していて、しかも
      本筋とMVの同じ場面を2回映すことになる時は、本筋のズレに揃える。
    戻り: (新プラン, つないだ数, 冒頭を揃えたか)
    """
    slopes = slopes if slopes is not None else {}

    def _off(seg):
        return None if seg[2] is None else float(seg[2]) - float(seg[0])

    def _plain(seg):
        m = slopes.get(round(float(seg[0]), 2))
        return m is None or abs(float(m) - 1.0) <= 0.02

    plan = [tuple(x) for x in seg_plan]
    groups = []          # 各要素 = つなぐ区間のリスト
    merged = 0
    for seg in plan:
        g = groups[-1] if groups else None
        if (g and seg[2] is not None and g[-1][2] is not None
                and abs(float(seg[0]) - float(g[-1][1])) < 1e-3
                and _plain(seg) and _plain(g[-1])
                and abs(_off(seg) - _off(g[-1])) <= tol):
            g.append(seg)
            merged += 1
        else:
            groups.append([seg])

    def _wmed_off(g):
        # 長さで重みを付けた中央値のズレ（長い区間ほど正しい位置を代表する）
        pts = sorted((_off(x), float(x[1]) - float(x[0])) for x in g)
        tot = sum(w for _, w in pts); acc = 0.0
        for o, w in pts:
            acc += w
            if acc >= tot / 2.0:
                return o
        return pts[-1][0]

    out = []
    for g in groups:
        if len(g) == 1 or g[0][2] is None:
            out.append(g[0])
        else:
            o = _wmed_off(g)
            out.append((g[0][0], g[-1][1], max(0.0, float(g[0][0]) + o)))
    lead_fixed = False
    if len(out) >= 2:
        # 本筋 = いちばん長い採用区間
        idx = max((i for i, x in enumerate(out) if x[2] is not None),
                  key=lambda i: out[i][1] - out[i][0], default=None)
        if idx is not None and idx > 0:
            main = out[idx]
            moff = _off(main)
            lead = out[:idx]
            lead_len = float(main[0]) - float(out[0][0])
            lead_mv = [x for x in lead if x[2] is not None]
            overlap = any(float(x[2]) + (float(x[1]) - float(x[0])) > float(main[2]) + 0.5
                          and float(x[2]) < float(main[2]) + (float(main[1]) - float(main[0]))
                          for x in lead_mv)
            if (lead_mv and lead_len <= max_lead and overlap
                    and float(out[0][0]) + moff >= 0.0 and _plain(main)):
                out = [(out[0][0], main[1], float(out[0][0]) + moff)] + out[idx + 1:]
                lead_fixed = True
    return out, merged, lead_fixed


def smooth_sandwiched_jumps(seg_plan, video_audio, music_audio, vid_dur,
                            sr=11025, tol=1.0, max_run_sec=45.0, verbose=True):
    """前後を「同じズレ」の区間に挟まれた飛びを、聴き比べたうえで本筋に戻す。

    なぜ必要か（実例: 2026-11-11「Night Of Fire」）:
      17区間のうち大半は「MV = 曲 − 2.0秒」で一直線なのに、途中の5区間だけ
      MVの全然違う場所（135秒・151秒・65秒・43秒・168秒）に飛んでいた。
      サビのように同じ音が何度も出る所では、音内容アラインが「別の回のサビ」を
      選ぶことがあるため。映像は数秒おきに関係ない場面へ跳び、
      「末尾ズレ +61.9秒（×11.579）」のような補正不能の警告も出る。

    前後の区間のズレが同じ ＝ その間に曲の時間は足されても削られてもいない。
    なら、間の区間も同じズレ（MVの続き）で流せる可能性が高い。ただし本当に
    別の場所の音を差し込んだEditもあり得るので、決めつけずに聴き比べる:
      ・本筋の位置（前後と同じズレ）のMVの音と、曲の音のクロマ類似度を測る
      ・それが採用基準を満たし、かつ今の飛び先の9割以上の類似度なら本筋に戻す
      ・本筋の方が明らかに合わないなら、本当に別素材なので触らない
    さらに、飛びの長さが前後の一致区間の合計より長い時（どちらが本筋か
    言えない）や45秒を超える時は対象外。

    戻り: (新しいプラン, 戻した区間数)
    """
    try:
        segs = [(float(s), float(e), None if mv is None else float(mv))
                for s, e, mv in (seg_plan or [])]
        vid_dur = float(vid_dur)
    except (TypeError, ValueError, OverflowError):
        return list(seg_plan or []), 0
    if len(segs) < 3:
        return segs, 0
    off = lambda g: g[2] - g[0]
    feats = {}

    def _sim(s0, e0, mv0):
        if not feats:
            _ov, cv, fps = compute_features(video_audio, sr)
            _om, cm, _ = compute_features(music_audio, sr)
            try:
                k, kc = estimate_semitone_shift(video_audio, music_audio, sr)
                if k and kc >= 0.05:
                    cv = np.roll(cv, int(k), axis=0)
            except Exception:
                pass
            feats.update(cv=cv, cm=cm, fps=fps)
        cv, cm, fps = feats["cv"], feats["cm"], feats["fps"]
        a = int(round(s0 * fps)); k = int(round(mv0 * fps))
        n = min(int(round((e0 - s0) * fps)), cm.shape[1] - a, cv.shape[1] - k)
        if a < 0 or k < 0 or n < int(fps):
            return None
        return float(np.mean(np.sum(cm[:, a:a + n] * cv[:, k:k + n], axis=0)))

    fixed = 0; fixed_sec = 0.0
    i = 1
    while i < len(segs) - 1:
        A = segs[i - 1]
        if A[2] is None or segs[i][2] is None or abs(off(segs[i]) - off(A)) <= tol:
            i += 1; continue
        base = off(A)
        j = i
        while (j < len(segs) and segs[j][2] is not None
               and abs(off(segs[j]) - base) > tol):
            j += 1
        if j >= len(segs) or segs[j][2] is None:      # 右側に同じズレの区間が無い
            i += 1; continue                          # 次の区間を起点にして探し直す
        rs, re_ = segs[i][0], segs[j - 1][1]
        run = re_ - rs
        # 前後の「同じズレで連続している」長さ（根拠の強さ）
        left = 0.0; q = i - 1
        while q >= 0 and segs[q][2] is not None and abs(off(segs[q]) - base) <= tol:
            left += segs[q][1] - segs[q][0]; q -= 1
        right = 0.0; q = j
        while q < len(segs) and segs[q][2] is not None and abs(off(segs[q]) - base) <= tol:
            right += segs[q][1] - segs[q][0]; q += 1
        new_mv = rs + base
        ok = (run <= max_run_sec and run <= left + right
              and new_mv >= 0.0 and re_ + base <= vid_dur + 0.05)
        if ok:
            try:
                sim_main = _sim(rs, re_, new_mv)
                cur = [(_sim(g[0], g[1], g[2]), g[1] - g[0]) for g in segs[i:j]]
                cur = [(v, w) for v, w in cur if v is not None]
                sim_cur = (sum(v * w for v, w in cur) / sum(w for _, w in cur)) if cur else 0.0
            except Exception:
                sim_main = None; sim_cur = 0.0
            ok = (sim_main is not None and sim_main >= SEG_SCORE_TH
                  and sim_main >= 0.90 * sim_cur)
        if ok:
            segs[i:j] = [(rs, re_, new_mv)]
            fixed += (j - i); fixed_sec += run
        i += 1
    if fixed and verbose:
        print(f"  🧹 前後と同じズレに挟まれた飛び {fixed}区間（計{fixed_sec:.0f}秒）は、"
              f"本筋の位置でも音が合うことを確認 → MVの続きに戻しました")
    return segs, fixed


def _expand_unsafe_plan_ranges(seg_plan, total_dur, pad=0.25, min_show=0.75,
                               extra_unsafe_ranges=None):
    """None区間を前後へ広げ、短すぎるSHOW島を除去する。

    理想動画と同じく、判定境界で口が1〜2フレーム漏れることを避ける。
    mapped区間を分割した場合は、開始のMV時刻も同じ秒数だけ進める。
    """
    try:
        total_dur = max(0.0, float(total_dur))
        pad = max(0.0, float(pad)); min_show = max(0.0, float(min_show))
        clean = [(max(0.0, float(s)), min(total_dur, float(e)),
                  None if mv is None else float(mv))
                 for s, e, mv in seg_plan if float(e) > float(s)]
    except (TypeError, ValueError, OverflowError):
        return list(seg_plan or [])
    if not clean:
        return []

    raw_ranges = [(s, e) for s, e, mv in clean if mv is None]
    for item in extra_unsafe_ranges or []:
        try:
            a, b = float(item[0]), float(item[1])
            if np.isfinite(a) and np.isfinite(b) and b > a:
                raw_ranges.append((max(0.0, a), min(total_dur, b)))
        except (TypeError, ValueError, IndexError, OverflowError):
            continue
    raw_unsafe = [(max(0.0, s - pad), min(total_dur, e + pad))
                  for s, e in raw_ranges]
    unsafe = []
    for s, e in sorted(raw_unsafe):
        if unsafe and s <= unsafe[-1][1] + 1e-9:
            unsafe[-1] = (unsafe[-1][0], max(unsafe[-1][1], e))
        else:
            unsafe.append((s, e))

    boundaries = {0.0, total_dur}
    for s, e, _ in clean:
        boundaries.update((s, e))
    for s, e in unsafe:
        boundaries.update((s, e))
    boundaries = sorted(x for x in boundaries if 0.0 <= x <= total_dur)

    pieces = []
    oi = 0
    for a, b in zip(boundaries, boundaries[1:]):
        if b <= a + 1e-9:
            continue
        mid = (a + b) * 0.5
        while oi + 1 < len(clean) and mid >= clean[oi][1] - 1e-9:
            oi += 1
        os_, oe, omv = clean[oi]
        in_source = os_ - 1e-9 <= mid < oe + 1e-9
        blocked = any(a < ue - 1e-9 and b > us + 1e-9 for us, ue in unsafe)
        mapped = None
        if in_source and omv is not None and not blocked:
            mapped = omv + (a - os_)
        if mapped is not None and b - a < min_show - 1e-9:
            mapped = None
        pieces.append((a, b, mapped))

    merged = []
    for s, e, mv in pieces:
        if not merged:
            merged.append((s, e, mv)); continue
        ps, pe, pmv = merged[-1]
        continuous_map = (pmv is not None and mv is not None
                          and abs(mv - (pmv + (s - ps))) <= 0.03)
        if (pmv is None and mv is None) or continuous_map:
            merged[-1] = (ps, e, pmv)
        else:
            merged.append((s, e, mv))
    return merged


def process_with_youtube(urls, music_path, loop_path, output_path, tmp_dir):
    # urls は候補URLのリスト（後方互換で単一strも可）。静止画/短すぎ候補は飛ばす。
    if isinstance(urls, str):
        urls = [urls]
    # ── 段階ごとの所要時間ログ ──
    #   「波形で合わせるだけなのに遅い」時に、DL / 波形照合 / 合成のどこで
    #   時間を使ったかを数字で見えるようにする（環境変数 DJVM_TIMING=1 で詳細表示）。
    import time as _time
    _t_start = _time.time()
    _t_marks = {"start": _t_start}
    def _stage(name):
        now = _time.time()
        prev = _t_marks.get("_last", _t_start)
        _t_marks[name] = now
        _t_marks["_last"] = now
        if os.environ.get("DJVM_TIMING", "1") != "0":
            print(f"     ⏱ {name}: {now - prev:.1f}秒")
    # 曲の長さ（候補が短すぎないかの判定に使う）
    try:
        _music_dur_pre = get_audio_duration_accurate(music_path)
    except Exception:
        _music_dur_pre = 0
    video_path = None
    chosen_url = urls[0] if urls else ""
    # 波形検証で全候補が閾値未満だった時の保険：最も一致した候補を覚えておく。
    _best_verify = {"score": -1.0, "vp": None, "url": None}
    for i, u in enumerate(urls):
        cand_dir = tmp_dir / f"cand{i}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        vp = download_video(u, cand_dir)
        if vp is None or not Path(vp).exists():
            continue
        # 最後の候補以外なら、静止画 or 曲より極端に短いMV は飛ばして次へ
        if i < len(urls) - 1:
            if is_static_video(vp):
                print("  ⚠️ この候補は静止画（ジャケ画像/音声のみのアップロード）でした → 次の候補を試します")
                continue
            try:
                _vd = get_duration(vp)
            except Exception:
                _vd = 0
            if _music_dur_pre and _vd and _vd < _music_dur_pre * 0.6:
                print(f"  ⚠️ この候補はMVが短すぎ（{_vd:.0f}秒 < 曲{_music_dur_pre:.0f}秒の6割）= 短縮版/別物の可能性 → 次の候補を試します")
                continue
        # ★中身の一致確認：タイトル+再生数で選んだ候補が別曲のことがある
        #   （例:「Ayo」を探して再生数の多い「Loyal」を掴む）。波形で本人確認し、
        #   一致しなければ次の候補へ。ただし——
        #   ◎最初の候補（i==0）は検証しない。自動選択はタイトル・アーティスト・
        #     公式性・再生数で最良の1本を既に1位にしている。Remix/別アレンジは
        #     原曲MVと通常波形が似ないため（例: Cake by the Ocean Remixは波形0.16）、
        #     ここで波形一致だけを見ると“正しい公式MV”まで捨ててしまう。
        #     波形照合は2位以降にだけ効かせ、1位が明らかな別曲だった場合の拾い直しに使う。
        if (_AUTO_VERIFY_CANDIDATES and len(urls) > 1
                and 0 < i < len(urls) - 1):
            try:
                _ok, _vscore = verify_candidate_by_waveform(
                    music_path, vp, music_dur=_music_dur_pre)
            except Exception:
                _ok, _vscore = True, 0.0
            if _vscore > _best_verify["score"]:
                _best_verify = {"score": _vscore, "vp": vp, "url": u}
            if not _ok:
                print(f"  🔎 波形照合: この候補は別の曲の可能性（一致 {_vscore:.2f}）→ 次の候補を試します")
                continue
            print(f"  🔎 波形照合: この曲だと確認（一致 {_vscore:.2f}）→ 採用")
        video_path = vp
        chosen_url = u
        break
    # 全候補が波形検証で落ちた時の保険：最も一致が高かった候補を採用（無音回避）。
    if video_path is None and _best_verify["vp"] is not None:
        print(f"  🔎 波形照合: 確証は得られませんでしたが、最も一致した候補"
              f"（一致 {_best_verify['score']:.2f}）を使います")
        video_path = _best_verify["vp"]
        chosen_url = _best_verify["url"]
    if video_path is None:
        print("  ❌ 有効な映像が取得できませんでした")
        # 黙って return すると完成数に数えられ、画面の「作れなかった曲」にも出ない。
        raise RuntimeError("MVの映像をダウンロードできませんでした（URL欄に別のURLを貼ると作れることがあります）")

    # 自動で選ばれたMVが曲より極端に短い＝短縮版/別物の可能性。
    # 候補が1個しか無いと「短すぎスキップ」が飛び先を持てないので、ここで手動URL上書きの機会を与える。
    try:
        _chosen_dur = get_duration(video_path)
    except Exception:
        _chosen_dur = 0
    if _music_dur_pre and _chosen_dur and _chosen_dur < _music_dur_pre * 0.6:
        print(f"  ⚠️ 見つかったMVが短いです（{_chosen_dur:.0f}秒 / 曲{_music_dur_pre:.0f}秒）= 短縮版/別物かもしれません。")
        print("     ※短いMVだと後半の映像が足りず繰り返しになりがちですが、このまま自動で進めます。")
        _alt = ""   # 自動モード: Enter入力を求めず、上書きせずそのまま進む
        if _alt.startswith("http"):
            _adir = tmp_dir / "cand_manual"
            _adir.mkdir(parents=True, exist_ok=True)
            _avp = download_video(_alt, _adir)
            if _avp and Path(_avp).exists():
                video_path = _avp
                chosen_url = _alt
                try:
                    _nd = get_duration(video_path)
                except Exception:
                    _nd = 0
                print(f"  ✅ 手動指定のMVを使用します（{_nd:.0f}秒）")
            else:
                print("  ⚠️ 手動URLのダウンロードに失敗 → 元のMVのまま進めます")

    _stage("MVダウンロード")
    vid_dur    = get_duration(video_path)
    music_dur  = get_audio_duration_accurate(music_path)
    if music_dur < 1.0:
        print(f"\n❌ 音楽ファイルの長さが取得できません（{music_dur:.2f}秒）: {music_path.name}")
        return

    # 「準・原曲エディット」判定: Intro/Extended/Short等のDJエディットで、
    # Remix/Bootlegではないもの。中身がほぼ原曲なのでカット編集に飛ばさず同期優先にする。
    _tags = get_metadata(music_path)
    _name_for_edit = f"{_tags.get('title','')} {music_path.stem}".lower()
    _is_remix_word = bool(re.search(r'(remix|bootleg|rmx|rework|refix|flip|mashup|mash-up|bounce|vip|\bdub\b)', _name_for_edit))
    _is_edit_word  = bool(re.search(r'(intro|extended|\bshort\b|\bclean\b|\bradio edit\b|\bradio\b|\bedit\b|\bedits\b)', _name_for_edit))
    is_quasi_original = _is_edit_word and not _is_remix_word
    if is_quasi_original:
        print(f"  ℹ️  Edit/原曲系（Intro/Extended/Edit等・同一音源）→ 波形ファーストで合わせます")
    elif _is_remix_word:
        print(f"  ℹ️  Remix → 波形でテンポを探して合わせます（無理ならリップシンク）")

    print(f"\n  音楽: {music_dur:.1f}秒 / YouTube映像: {vid_dur:.1f}秒")

    # 時系列そのまま等速モード：手動フラグ STRAIGHT_MODE=True の時だけ（editは口パク同期に戻す）
    if STRAIGHT_MODE:
        print("  🛡️ 絶対安全ポリシー: 時系列直流しでも未証明の人物MVは表示しません")
        make_plain_mv_sync(
            video_path, music_path, output_path, tmp_dir,
            safe_no_mouth=True)
        try:
            mb = output_path.stat().st_size / 1024 / 1024
            print(f"  ✅ 完成: {output_path.name} ({mb:.1f} MB)")
        except Exception:
            pass
        return

    if not has_audio(video_path):
        # ファイル名にRemix表記が無くても、比較音声が無ければ同期は証明不能。
        # Club Mix等の命名漏れで未同期の人物MVを出さない。
        print(f"  ⚠️  映像に音声なしで同期不能 → 口元なし映像だけで全編作成")
        make_plain_mv_sync(video_path, music_path, output_path, tmp_dir,
                           safe_no_mouth=True)
        mb = output_path.stat().st_size / 1024 / 1024
        print(f"  ✅ 完成: {output_path.name} ({mb:.1f} MB)")
        return

    if REQUIRE_VOCAL_PROOF_FOR_VISIBLE_FACES:
        # 伴奏が同一なら、歌詞が別でもfull-mix NCCは0.98近くになり得る。
        # したがってファイル名・テンポ・伴奏波形を人物表示の証明に使わず、
        # clean vocal + HuBERT/strict Demucsが全編品質ゲートを通った場合だけ
        # 人物MVを採用する。部分成功はPro側のunsafe rangeで非人物背景へ送る。
        print("  🎤 人物表示の必須条件: clean-vocal発音タイミングを全編検証")
        if _try_vocal_lipsync(
                music_path, video_path, output_path, tmp_dir, music_dur):
            return
        print("  🛡️ 発音タイミングを証明できません → 全編を口元なし映像へ退避")
        make_plain_mv_sync(
            video_path, music_path, output_path, tmp_dir,
            safe_no_mouth=True)
        mb = output_path.stat().st_size / 1024 / 1024
        print(f"  ✅ 完成: {output_path.name} ({mb:.1f} MB)")
        return

    # 波形ファースト：edit / Remix / 原曲すべて、まず波形でMVに合わせる。
    print(f"\n🔍 区間アライメント解析中（まず波形でMV対応箇所を検索）...")
    video_audio = wav_to_array_path(video_path, duration=min(vid_dur, 360))
    music_audio = wav_to_array_path(music_path, duration=music_dur)
    # テンポ補正の「方式違い」を後で試すため、補正前のMVを覚えておく
    _orig_video_path, _orig_vid_dur = video_path, vid_dur
    _adj_rate, _adj_vs = None, None

    # Remixはテンポが数%違うことがある（例: 75↔70）。BPM検出は当てにならないので、
    # 波形を色々な倍率で試して「一番一直線に揃う倍率」を探し、合えばMVを補正して等速で乗せる。
    remix_aligned = False  # リミックスで拍が一直線に揃った（＝MV全体を当てて流せる）
    remix_lipsync_attempted = False
    # ★テンポ探索はファイル名に関係なく全曲で走らせる。
    #   以前は名前に remix/bootleg/rmx 等がある時だけ探索しており、
    #   Club Mix / Extended Mix / Sped Up / Nightcore / Slowed / 表記なしRemix を
    #   丸ごと取りこぼしていた（テンポ差が最も大きい種類がまさにここ）。
    #   名前は「ヒント」に格下げし、実測を判断の主にする。
    #   同一音源なら best_rate≈1.000 で等倍と同じ一直線度になり、
    #   「等倍より0.10以上良い」条件を満たさないので原曲/Editの挙動は変わらない。
    _name_says_remix = bool(_is_remix_word and not is_quasi_original)
    best_rate, lock, lock_1p0 = find_best_mv_tempo(video_audio, music_audio)
    print(f"  🎚 テンポ探索: 最良 ×{best_rate:.3f}（一直線度 {lock*100:.0f}% / 等倍は {lock_1p0*100:.0f}%）")
    _tempo_evidence = bool(abs(best_rate - 1.0) > 0.005
                           and (lock - lock_1p0) >= 0.10
                           and lock >= TEMPO_ADJUST_MIN_LOCK)
    # ★【B】探索結果を、両音源の実測BPM比で裏取りする。
    #   一直線度は同一音源でも別倍率に高い点を付けることがある
    #   （実例: 等倍54%に対し×1.010が79%。実際は同テンポだった）。
    #   BPMを独立に測って「ほぼ同じ」と出たら、探索結果は採用しない。
    if _tempo_evidence:
        _ok_rate, _bpm_ratio, _bpm_msg = verify_tempo_by_bpm(
            music_audio, video_audio, best_rate)
        if not _ok_rate:
            print(_bpm_msg)
            best_rate, lock = 1.0, lock_1p0
            _tempo_evidence = False
    # ★【C】一直線度で差が出なかった時は、ズレの増え方からテンポ差を直接測る。
    #   曲が短い／テンポ差が小さいと、等倍のままでもズレが1秒以内に収まり
    #   「等倍も正解も一直線度100%」になって見分けられない。
    #   （実測: 70秒・MVが2%遅い → 補正されず最後で1.4秒ズレた）
    #   ここでは前半〜後半の各所で「MVと何秒ずれているか」を測り、その傾きを使う。
    #   直線にきれいに乗った時だけ採用し、それ以外は従来どおり（何もしない）。
    _drift_evidence = False
    if not _tempo_evidence:
        _dr, _dinfo = measure_tempo_drift(video_audio, music_audio)
        if _dr is not None and 0.004 <= abs(_dr - 1.0) <= 0.08:
            print(f"  ⏱ 前半と後半のズレの増え方からテンポ差 ×{_dr:.4f} を実測"
                  f"（{_dinfo['span']:.0f}秒で {_dinfo['drift']:+.2f}秒ずれていく / "
                  f"{_dinfo['inliers']}か所で一致・誤差{_dinfo['sigma']*1000:.0f}ms）"
                  f" → MVを補正します")
            best_rate = float(_dr)
            lock = max(lock, lock_1p0)
            _tempo_evidence = True
            _drift_evidence = True
    # テンポ差が「明確」と言える条件（一直線度の差、またはズレの実測）
    _tempo_clear = bool(((lock - lock_1p0) >= 0.10 and lock >= TEMPO_ADJUST_MIN_LOCK)
                        or _drift_evidence)
    if _tempo_evidence and not _name_says_remix and not _drift_evidence:
        print(f"  🔎 名前に表記はありませんが、テンポ差 ×{best_rate:.3f} を実測"
              f"（等倍{lock_1p0*100:.0f}%→{lock*100:.0f}%）→ 別テンポ音源として扱います")
    is_rmx_measured = bool(_name_says_remix or _tempo_evidence)
    # ────────────────────────────────────────────────
    # 【観測のみ】音源とMVの関係を1つの記述子にまとめてログへ出す。
    #
    #   将来的には「複数の音響仮説を同時採点して区間ごとに最適経路を選ぶ」
    #   設計（RelationshipDescriptor）へ移す方向で合意しているが、
    #   いきなり判定を任せると、今の波形→クロマ→音内容→Proというカスケードを
    #   全部作り直すことになり、検証済みの経路を壊す。
    #   そこで今は「判定には一切使わず、実際の値を記録するだけ」にする。
    #   利用ログに貯まった実データを見てから、移行の是非と閾値を決める。
    #   ★この値を条件分岐に使わないこと（使うなら移行の設計をしてから）。
    try:
        _key_shift, _key_conf = estimate_semitone_shift(video_audio, music_audio)
    except Exception:
        _key_shift, _key_conf = 0, 0.0
    print(f"  🧬 関係推定[観測のみ]: tempo={best_rate:.3f} key={_key_shift}半音"
          f"(確信{_key_conf:.2f}) 一直線度={lock:.2f} 等倍={lock_1p0:.2f} "
          f"名前ヒント={'あり' if _name_says_remix else 'なし'} "
          f"実測根拠={'あり' if _tempo_evidence else 'なし'} "
          f"長さ比={music_dur / max(0.1, vid_dur):.3f}")
    if is_rmx_measured:
        if lock < 0.45:
            # ★以前はここで「Proリップシンク1発勝負 → ダメなら素のMV」で return していた。
            #   そのため名前に Remix/Bootleg 等があるだけで
            #   🌊生波形追従 → クロマ → 音内容アライン の3段を一度も通らず、
            #   Proの品質ゲートに落ちた瞬間に「オフセット0の素MV」で終わっていた。
            #   （実例: 「言った!!(Remix)」。Proは MV=曲+16.4秒 を掴んでいたのに
            #     HuBERT類似度だけで落選し、同期なしのMVが出力された。
            #     同じ曲でも名前に Remix が無い GASOLINA 等は通常カスケードに入れて
            #     音内容アラインで配置できていた＝名前だけで結果が変わっていた。）
            #   名前は「ヒント」であって根拠ではないので、まず波形カスケードを通す。
            #   Proを試す機会は失わない: 下のカスケードが「生波形で同一音源と確定」
            #   できなかった時点で、クロマより先にProを呼ぶ（remix_lipsync_attempted
            #   で二重実行も防ぐ）。
            print(f"  ⚠️ どのテンポでも波形が一直線に揃わない（別アレンジの可能性）"
                  f" → それでも先に生波形で対応箇所を探します")
            # ★波形が一直線に揃わなくても、テンポ比そのものは信用できることが多い。
            #   Remixは構成を並べ替える（サビ始まり等）ので窓が一直線に並ばず一直線度は
            #   下がるが、「等倍より明確に良い倍率」が出ているなら倍率は本物。
            #   ここでMVを合わせずに渡すと、19%もテンポが違う映像のままDTWに投げることに
            #   なり、伸縮を吸収しきれず失敗する（実例: Dj Dark Remix ×1.20 を等倍のまま
            #   渡して一致0.46で不採用）。補正してからリップシンクへ渡す。
            if ((abs(best_rate - 1.0) > 0.005 or _drift_evidence) and _tempo_clear):
                print(f"  🎚 テンポ差 ×{best_rate:.3f} は明確（等倍{lock_1p0*100:.0f}%→{lock*100:.0f}%）"
                      f" → MVを補正してからリップシンクします")
                # 「レコードを速く回した」編集か自動判定（音程も一緒に動いたか）
                _vs, _sh, _cf = looks_like_varispeed(
                    video_audio, music_audio, best_rate)
                if _vs:
                    print(f"     🎼 キーも{_sh}半音ずれ → レコードを速く回した編集と判断"
                          f"（音程ごと合わせます）")
                adj = make_tempo_adjusted_mv(video_path, best_rate, tmp_dir,
                                             varispeed=_vs)
                if adj is not None:
                    video_path = adj
                    _adj_rate, _adj_vs = best_rate, bool(_vs)
                    vid_dur = get_duration(video_path) or (vid_dur / best_rate)
                    video_audio = wav_to_array_path(video_path, duration=min(vid_dur, 360))
            # ★ここで return しない。下の🌊生波形追従カスケードへ合流する。
        # 「MV全体を1オフセットで当てて流せる」のは拍が十分に一直線な時だけ。
        # lock 0.45〜0.80 は揃いが中途半端＝当て込み不可（後段でリップシンクへ回す）。
        remix_aligned = (lock >= 0.80)
        if (remix_aligned and abs(best_rate - 1.0) > 0.003
                and _tempo_clear):
            print(f"  🎚 MVを ×{best_rate:.3f} にテンポ補正して波形を合わせます...")
            # 「レコードを速く回した」編集か自動判定（音程も一緒に動いたか）
            _vs, _sh, _cf = looks_like_varispeed(
                video_audio, music_audio, best_rate)
            if _vs:
                print(f"     🎼 キーも{_sh}半音ずれ → レコードを速く回した編集と判断"
                      f"（音程ごと合わせます）")
            adj = make_tempo_adjusted_mv(video_path, best_rate, tmp_dir,
                                         varispeed=_vs)
            if adj is not None:
                video_path = adj
                _adj_rate, _adj_vs = best_rate, bool(_vs)
                vid_dur = get_duration(video_path) or (vid_dur / best_rate)
                video_audio = wav_to_array_path(video_path, duration=min(vid_dur, 360))
        elif (not remix_aligned and abs(best_rate - 1.0) > 0.005
                and _tempo_clear):
            # 一致率は中間的でも「等倍よりこの倍率の方が明確に揃う」なら、テンポ差は本物。
            # ここでMVを合わせておかないと、19%もテンポが違う映像のまま
            # リップシンクに渡すことになり、DTWが巨大な伸縮を吸収しきれず失敗する
            # （実例: Dj Dark Remix x1.19 を等倍のまま渡して一致0.46で不採用）。
            print(f"  🎚 テンポ差 ×{best_rate:.3f} が明確 → MVを補正してからリップシンクします")
            # 「レコードを速く回した」編集か自動判定（音程も一緒に動いたか）
            _vs, _sh, _cf = looks_like_varispeed(
                video_audio, music_audio, best_rate)
            if _vs:
                print(f"     🎼 キーも{_sh}半音ずれ → レコードを速く回した編集と判断"
                      f"（音程ごと合わせます）")
            adj = make_tempo_adjusted_mv(video_path, best_rate, tmp_dir,
                                         varispeed=_vs)
            if adj is not None:
                video_path = adj
                _adj_rate, _adj_vs = best_rate, bool(_vs)
                vid_dur = get_duration(video_path) or (vid_dur / best_rate)
                video_audio = wav_to_array_path(video_path, duration=min(vid_dur, 360))
        elif not remix_aligned and abs(best_rate - 1.0) > 0.003:
            print(f"  ℹ️ 一致率が中間的で根拠も弱いため、MVを変形せず原版を保持")
        else:
            print(f"  ℹ️ 等倍と大差なし → テンポ補正せず等倍で配置")

        # lock 0.45〜0.80は「一部は合うが、MV全編を1本の時間軸では
        # 流せない」remix。remix_aligned=False を記録するだけで伴奏波形/クロマへ
        # 進むと、ボーカル位置が違うのに通常同期を採用することがあるため、
        # この帯は「クロマより先にPro」を守る必要がある。
        # ★ただしPro自体は、生波形で同一音源と確定できなかった後に呼ぶ。
        #   生波形は「同一音源なら一意に指す」最も強い証拠で、しかもProの
        #   1/10以下のコスト（実測 13秒 対 2〜4分）。先にProを走らせると、
        #   波形で一発で解ける曲にまでDemucs+HuBERTを掛けることになる。
        #   Pro優先の意図（クロマに先を越させない）は維持したまま、
        #   順番だけ「生波形 → Pro → クロマ/音内容」に入れ替える。
        if not remix_aligned:
            print(f"  🎤 部分的なテンポ一致（{lock*100:.0f}%） → "
                  f"まず生波形、合わなければボーカル・リップシンクを優先")

    # ── 全編・生波形・等間隔追従（単調制約なし）──
    #   各窓の絶対ベストMV位置を生波形NCCで実測し、波形が指す所へそのまま置く。
    #   クロマ補正もインスタンス選択もドリフト補正も使わない（同一音源なら波形が一意に指す）。
    print(f"  🌊 全編を生波形で追従中（単調制約なし）...")
    # 名前だけでRemixを識別すると「Club Mix」「Version」等が漏れる。
    # 口を見せる全経路を同じ厳格基準に固定し、確証のある波形一致島だけSHOW。
    # 孤立した弱窓は推測補間せず、残りはPro/安全映像へ送る。
    # 元祖版と同じ検出設定に戻す。fail-closed版は「未証明の口を絶対出さない」ために
    #   ・しきい値を 0.60→0.72 に上げ
    #   ・孤立1窓の補間を止めて
    # 一致区間を意図的に削っていた（実測 94%→84%／7区間→16区間にフィラー断片が発生）。
    # 波形が同一音源を指す限り、その1窓(2秒)も同じテイクの続きなので、
    # 元祖の 0.60＋孤立窓補間でつなぎ、フィラー断片化を防ぐ。
    _wf_match_th = 0.60
    seg_plan, _confs, score = waveform_track_plan(
        music_audio, video_audio, 11025, music_dur, vid_dur,
        win=4.0, hop=2.0, match_th=_wf_match_th,
        interpolate_single_gap=True)
    p80 = score["p80"]; strong_frac = score["strong_frac"]; match_ratio = score["match_ratio"]
    print(f"  📊 波形一致: 強一致率{strong_frac*100:.0f}% / p80={p80:.2f} / 一致区間{match_ratio*100:.0f}%")
    # ★テンポ補正の「方式違い」をもう一度だけ試す（2026-11-29）。
    #   テンポ補正には ①音程を保って速さだけ変える(atempo) ②レコードのように
    #   音程ごと変える(varispeed) の2方式があり、どちらで作られたMVかは
    #   キー推定（整数半音）で決めている。×1.05 のような小さな差だと音程差は
    #   0.85半音しかなく、0か1かの推定が外れやすい。方式を外すと音程がずれたまま
    #   になり、生波形は同じ録音でも一致0%になる。その結果、原曲どうしなのに
    #   Demucs＋HuBERT＋Whisper の重い経路へ回り、1曲6〜7分かかっていた
    #   （実例: 磁石 / 小さな恋のうた ×1.050 → 波形p80=0.12〜0.19）。
    #   もう一方の方式で「音だけ」作って照合し直す（映像は作らない・数秒）。
    #   同一音源と言える強さで合った時だけ採用し、映像もその方式で作り直す。
    #   合わなければ何も変えない（従来どおり）。
    if (_adj_rate is not None
            and not ((p80 >= 0.78) or (strong_frac >= 0.30))):
        _alt_vs = not _adj_vs
        try:
            _af = ((f"aresample=44100,asetrate=44100*{_adj_rate:.6f},aresample=44100")
                   if _alt_vs else f"atempo={_adj_rate:.6f}")
            _alt_wav = Path(tmp_dir) / ("mv_alt_tempo_vs.wav" if _alt_vs
                                        else "mv_alt_tempo.wav")
            _r = subprocess.run(
                ["ffmpeg", "-y", "-i", str(_orig_video_path), "-vn",
                 "-t", str(min(_orig_vid_dur, 360 * _adj_rate)),
                 "-af", _af, "-ac", "1", "-ar", "11025", str(_alt_wav)],
                capture_output=True, text=True, errors="replace")
            if _r.returncode == 0 and _alt_wav.exists():
                _alt_audio = wav_to_array_path(_alt_wav)
                _alt_dur = len(_alt_audio) / 11025.0
                _alt_plan, _alt_confs, _alt_score = waveform_track_plan(
                    music_audio, _alt_audio, 11025, music_dur, _alt_dur,
                    win=4.0, hop=2.0, match_th=_wf_match_th,
                    interpolate_single_gap=True)
                _ap80, _asf = _alt_score["p80"], _alt_score["strong_frac"]
                _mode = "音程ごと（レコード式）" if _alt_vs else "音程はそのまま"
                print(f"  🔁 補正方式を変えて再照合（{_mode}・×{_adj_rate:.3f}）: "
                      f"強一致率{_asf*100:.0f}% / p80={_ap80:.2f}")
                if (_ap80 >= 0.78) or (_asf >= 0.30):
                    _adj2 = make_tempo_adjusted_mv(_orig_video_path, _adj_rate,
                                                   tmp_dir, varispeed=_alt_vs)
                    if _adj2 is not None:
                        print(f"  ✅ この方式で同一音源と確定 → 重いリップシンクを使わず波形で仕上げます")
                        video_path = _adj2
                        vid_dur = get_duration(video_path) or _alt_dur
                        video_audio = wav_to_array_path(
                            video_path, duration=min(vid_dur, 360))
                        _adj_vs = _alt_vs
                        seg_plan, _confs, score = waveform_track_plan(
                            music_audio, video_audio, 11025, music_dur, vid_dur,
                            win=4.0, hop=2.0, match_th=_wf_match_th,
                            interpolate_single_gap=True)
                        p80 = score["p80"]; strong_frac = score["strong_frac"]
                        match_ratio = score["match_ratio"]
                        print(f"  📊 波形一致（作り直したMV）: 強一致率{strong_frac*100:.0f}%"
                              f" / p80={p80:.2f} / 一致区間{match_ratio*100:.0f}%")
                else:
                    print(f"     → こちらも合わないので、別録音・別アレンジと判断します")
        except Exception as _e:
            print(f"  (補正方式の再照合に失敗: {_e})")
    _stage("波形照合")
    print(f"     （短いEdit/Hook/Introは“合う所が強ければ”同一音源。MV外の区間はフィラーに回します）")

    if not seg_plan:
        safe_fallback = True
        print(f"  ⚠️  MVと対応する区間が見つからず → 口元なし映像だけで作成")
        make_plain_mv_sync(video_path, music_path, output_path, tmp_dir,
                           safe_no_mouth=safe_fallback)
        mb = output_path.stat().st_size / 1024 / 1024
        print(f"  ✅ 完成: {output_path.name} ({mb:.1f} MB)")
        return

    # 同一音源の「信頼できる部分があるか」の判定。
    #   ・p80が高い（大半が高精度で一致）   …通常のEdit/原曲
    #   ・または強一致率が一定以上（一部しかMVに無くても、その一部が確実に一致）
    #     →短いHook/Intro/Short Editでも同一音源と正しく判定できる
    # ただし、これは弱区間まで「同一音源」とみなす許可ではない。
    # Remixの後半にある連続弱区間は、下の局所Pro経路で別々に再解析する。
    same_source = (p80 >= 0.78) or (strong_frac >= 0.30)
    # ★同一音源と確定した曲に限り、「採用区間のズレが全部同じ」なら
    #   間の弱窓フィラーを同じズレで埋め直す（詳細は bridge_constant_offset）。
    if same_source:
        seg_plan, _dom_off = bridge_constant_offset(
            seg_plan, music_dur, vid_dur)
    # 波形が「同一音源」と断じた場合は、その一致区間のMVはまさにこの音を
    # 鳴らしている本人の映像＝音の同一性そのものが口元の証明になる。
    # よって同一音源は波形だけで完結させ、clean vocal無声マスクも安全境界拡張も
    # 適用しない（息継ぎやインスト部で人物が消える問題の根治）。
    # 別マスター推定（クロマ/音内容アライン）でのみ厳格な追加検証を課す。
    _strict_remix_show = not same_source
    _content_align_used = False   # 音内容アライン採用時のみ末尾ズレ補正を効かせる
    if not same_source:
        # 生波形が合わない＝別マスターの可能性。だが同じ曲ならクロマ(メロディ)は合う。
        # 元祖版のカスケード: クロマ一致 → 音内容アライン → リップシンク → 原曲MVそのまま。
        # クロマ/音内容で配置した場合も、この後の clean-vocal 無声マスク等の安全機構は
        # seg_plan に対して従来どおり効く（配置の根拠が増えるだけで検証は減らない）。
        #
        # ★Remix判定の曲は、クロマより先にProリップシンクを試す。
        #   理由は上の「lock 0.45〜0.80」の注記と同じで、別アレンジでは
        #   クロマ/音内容が先に弱い根拠で配置を決めてしまうことがある。
        #   以前は lock<0.45 と lock<0.80 の2か所で波形より前にProを呼んでいたが、
        #   それを「生波形で同一音源と確定できなかった後」のここ1か所に集約した。
        #   生波形で確定した曲（same_source）はこのブロックに来ないので、
        #   波形で解ける曲にDemucs+HuBERTを掛けることがなくなる。
        # ★2026-11-29 名前に Remix 等の表記が無い曲（原曲扱い）は、テンポ差を
        #   実測していても、先にクロマ/音内容アラインを試す（Proは後回し）。
        #   実例: 磁石 / 小さな恋のうた は「MVだけ別録音・5%遅い」だった。
        #   ×1.05 を検出 → Remix扱い → クロマより先にPro、という順番のせいで、
        #   別録音の原曲で一番うまくいく「メロディで1本につなぐ」方法を一度も
        #   試さず、一致度の低い口パク合わせ（発音類似0.29）で完成していた。
        #   Beat It（MVだけ別録音・等倍）は クロマ→音内容アライン で
        #   曲2〜213秒をMVに1本で配置でき、うまくいっていた。
        #   テンポ補正は既に済んでいるので、この曲たちも同じ道に乗せる。
        #   構成を組み替える本物のRemix（一直線度が低い）や、名前にRemix等が
        #   ある曲は、従来どおりProを先にする。
        _original_take_first = bool((not _name_says_remix) and lock >= 0.50)
        if _original_take_first and is_rmx_measured and not remix_lipsync_attempted:
            print(f"  🎼 原曲の別録音の可能性（名前にRemix表記なし・一直線度{lock*100:.0f}%）"
                  f" → 口パク合わせより先に、メロディ/音内容で1本につなぐ方法を試します")
        if (is_rmx_measured and not remix_lipsync_attempted
                and not _original_take_first):
            print(f"  🎤 別アレンジの可能性 → クロマより先にボーカル・リップシンクを試します")
            remix_lipsync_attempted = True
            if _try_vocal_lipsync(music_path, video_path, output_path,
                                  tmp_dir, music_dur):
                return
            print("  ↪︎ リップシンクの信頼度が足りないため、メロディ/音内容でも探します")
        print(f"  ↪︎ 生波形では合わない（強一致率{strong_frac*100:.0f}%）→ クロマ（メロディ）で合わせ直します...")
        cseg_plan, cconf, cuniq = align_segments(video_audio, music_audio)
        cmatch = (sum(e - s for s, e, mv in cseg_plan if mv is not None) / music_dur) if music_dur > 0 else 0.0
        cn = sum(1 for s, e, mv in cseg_plan if mv is not None)
        chroma_ok = (cn > 0 and cconf >= 0.50 and cmatch >= 0.40)
        is_rmx = is_rmx_measured

        if chroma_ok and cuniq >= 0.12:
            # メロディが一意に合う（別マスターでも素直に対応）→ そのまま採用（令和ver等）
            print(f"  ✅ クロマで一致（スコア{cconf:.2f} / 一致率{cmatch*100:.0f}% / 一意性{cuniq:.2f}）→ メロディ基準で配置")
            seg_plan = cseg_plan
        elif chroma_ok and (_cap := content_align_plan(music_audio, video_audio, music_dur, vid_dur, 11025)):
            # 音内容アライン（6/24 fix_mv_align 方式）。slope≈1 の連続ランだけ使うので
            # 反復のドリフト・末尾巻き戻りが出ない。リミックスにも“原曲＋イントロ”なEditにも有効。
            print(f"  ↪︎ 音内容アラインで配置（slope≈1ラン {len(_cap)}区間 / 連続前進）")
            seg_plan = _cap
            _content_align_used = True
        else:
            # クロマも安定ランも無い＝配置の根拠なし。
            #   ・Remix → リップシンク(fail-closed一式フル装備)を試す
            #   ・それも弱い → REMIX_SHOW_MV_WHEN_UNMATCHED で見せ方を選ぶ
            #       True(既定): 元祖版どおり原曲MVを素直に流す（口パクは合わないが
            #                   ずっと抽象背景よりMVが見える方を優先）
            #       False     : 未証明の口を出さない最厳格（認証Bロール/抽象背景）
            _safe_end = not REMIX_SHOW_MV_WHEN_UNMATCHED
            if is_rmx:
                print(f"  ⚠️ クロマでも合わない（{cconf:.2f}）→ リップシンクに切替")
                if (not remix_lipsync_attempted
                        and _try_vocal_lipsync(music_path, video_path, output_path, tmp_dir, music_dur)):
                    return
                if _safe_end:
                    print(f"  → リップシンクも弱い → 口元なし映像だけで安全側に仕上げます")
                else:
                    print(f"  → リップシンクも弱い → MVをそのまま流します（別アレンジのため同期なし・口は合いません）")
            else:
                # ★2026-12-18 原曲扱いの曲でも、MVをそのまま流す前に口パク合わせ(Pro)を
                #   最後の手段として試す。以前はRemix扱いの曲だけが試せて、原曲扱いは
                #   波形・メロディが外れると即「同期なし」になっていた。
                #   実例: Money Money（ラップ）。ラップはメロディが少なくクロマで合わない
                #   （0.89 / 一意性0.00）が、Pro は声の発音で合わせるのでラップ向き。
                #   Pro には品質ゲートがあり、合わなければ従来どおり下の処理に進む。
                if not remix_lipsync_attempted:
                    remix_lipsync_attempted = True
                    print(f"  ⚠️ クロマでも合わない（{cconf:.2f} / 一意性{cuniq:.2f}）"
                          f"→ 最後の手段として口パク合わせ（声の発音で合わせる・数分かかります）を試します")
                    if _try_vocal_lipsync(music_path, video_path, output_path,
                                          tmp_dir, music_dur):
                        return
                    print("  → 口パク合わせでも確信が持てませんでした")
                if _safe_end:
                    print(f"  ⚠️ クロマでも合わない（{cconf:.2f} / 一意性{cuniq:.2f}）→ 口元なし映像だけで安全側に仕上げます")
                else:
                    print(f"  ⚠️ クロマでも合わない（{cconf:.2f} / 一意性{cuniq:.2f}）→ MVをそのまま流します（同期なし）")
            make_plain_mv_sync(video_path, music_path, output_path, tmp_dir,
                               safe_no_mouth=_safe_end)
            try:
                mb = output_path.stat().st_size / 1024 / 1024
                print(f"  ✅ 完成: {output_path.name} ({mb:.1f} MB)")
            except Exception:
                pass
            return

    # フルミックスNCCだけでは、伴奏が同じまま歌だけ抜けるEditを見抜けない。
    # Demucsのclean vocalで“持続的な”無声を確認し、その範囲は波形一致が高くても隠す。
    # ★同一音源(波形厳密一致)のプランでは、一致区間のMVはまさにこの音を歌っている
    #   本人の映像＝口元は音の同一性で証明済み。息継ぎやフレーズ間の短い間(0.2〜0.5秒)
    #   まで隠すと計画が細断されて波形プランが死ぬ(実測: 156秒中125秒が非表示化)。
    #   → 「歌を丸ごと抜いた区間」だけを対象に持続無声(≥1.6秒)のみ検出する。
    #   クロマ/音内容アライン配置(別マスター推定)は根拠が弱いぶん短め(≥0.8秒)で検出。
    # 配置の根拠（波形一致 / クロマ一致 / 音内容アラインのslope≈1連続ラン）が
    # 取れたプランは、元祖版どおり素直にそのまま流す。
    # STRICT_MASK_FOR_ESTIMATED_PLACEMENT=True にすると、別マスター推定
    # （クロマ/音内容アライン）配置に対してだけ、clean vocal無声マスクと
    # 安全境界拡張を掛ける従来のfail-closed動作へ戻せる。
    #   ※既定Falseの理由: このマスクは連続配置を細切れにし（実測 6区間→12区間）、
    #     末尾ズレの内部伸縮補正まで無効化して、元祖版より明確に品質が落ちるため。
    #     根拠がまったく取れない場合は下の else 節でリップシンク→安全側へ退避するので、
    #     「未証明の口を出さない」という設計思想自体は保たれる。
    vocal_silence_ranges = None
    if not STRICT_MASK_FOR_ESTIMATED_PLACEMENT:
        if same_source:
            print("  ✅ 波形で同一音源と確定 → 波形プランだけで完成させます"
                  "（一致区間のMVはこの音そのものの映像）")
        else:
            print("  ✅ メロディ/音内容で配置を確定 → そのプランのまま完成させます")
    else:
        _mask_min_silence = 1.6 if same_source else 0.8
        try:
            import vocal_sync
            vocal_silence_ranges = vocal_sync.clean_vocal_silence_ranges(
                music_path, tmp_dir / "core_vocal_safety", music_dur,
                min_silence=_mask_min_silence, verbose=False)
        except Exception:
            vocal_silence_ranges = None

        if vocal_silence_ranges is None:
            print("  ⚠️ clean vocalの無声確認ができません → 波形一致だけでは人物を表示しません")
            if not remix_lipsync_attempted:
                remix_lipsync_attempted = True
                if _try_vocal_lipsync(
                        music_path, video_path, output_path, tmp_dir, music_dur):
                    return
            seg_plan = [(0.0, music_dur, None)]
        elif vocal_silence_ranges:
            hidden_vocal = sum(max(0.0, b - a) for a, b in vocal_silence_ranges)
            print(f"  🛡️ clean vocal無声: {len(vocal_silence_ranges)}区間 / "
                  f"{hidden_vocal:.1f}秒を口元非表示")

        if _strict_remix_show:
            strict_plan = _expand_unsafe_plan_ranges(
                seg_plan, music_dur, pad=0.25, min_show=0.75,
                extra_unsafe_ranges=vocal_silence_ranges)
            hidden_before = sum(e - s for s, e, mv in seg_plan if mv is None)
            hidden_after = sum(e - s for s, e, mv in strict_plan if mv is None)
            seg_plan = strict_plan
            if hidden_after > hidden_before + 0.01:
                print(f"  🛡️ Remix安全境界: NG側を前後0.25秒拡張 / "
                      f"0.75秒未満の口元SHOWを除外（非表示 {hidden_after:.1f}秒）")

    # ★同じズレの区間に挟まれた飛びは、聴き比べて合うなら本筋へ戻す
    #   （詳細は smooth_sandwiched_jumps。合わない飛び＝本物の並べ替えは残る）
    seg_plan, _n_smoothed = smooth_sandwiched_jumps(
        seg_plan, video_audio, music_audio, vid_dur)
    # ★音内容アラインの細切れを、ズレがほぼ一定なら1本につなぐ（詳細は関数の説明）
    if _content_align_used:
        try:
            _n_before = len(seg_plan)
            seg_plan, _n_merged, _lead_fixed = merge_drifting_runs(
                seg_plan, _CONTENT_ALIGN_SLOPES)
            for _s, _e, _m in seg_plan:      # つないだ区間は「末尾に着地する微伸縮」に任せる
                if _m is not None and (_e - _s) > 0:
                    _k = round(float(_s), 2)
                    _v = _CONTENT_ALIGN_SLOPES.get(_k)
                    if _v is not None and abs(float(_v) - 1.0) <= 0.02:
                        _CONTENT_ALIGN_SLOPES.pop(_k, None)
            if _n_merged or _lead_fixed:
                print(f"  🔗 ズレがほぼ一定の細切れ区間をつなぎました（{_n_before}区間→{len(seg_plan)}区間"
                      f"{'・冒頭を本筋に揃えてMVの同じ場面の二重表示を解消' if _lead_fixed else ''}）")
        except Exception as _e:
            print(f"  (区間をつなぐ処理に失敗: {_e})")

    # 波形が指すプランをそのまま採用（並べ替え・hook-firstは自然に出る）
    print(f"\n🎬 映像構成プラン（波形追従・{len(seg_plan)}区間）:")
    for s, e, mv in seg_plan:
        if mv is None:
            print(f"  曲 {s:6.1f}〜{e:6.1f}秒 : フィラー映像（MVに無い区間）")
        else:
            print(f"  曲 {s:6.1f}〜{e:6.1f}秒 : MVの {mv:.1f}秒〜")

    # 「前半の強一致だけでsame_source=True」の場合でも、Noneを
    # 一律にMVループへ逃がさない。Remix後半の長い弱区間だけ局所Pro候補にする。
    # ★以前はここで「vocal_silence_ranges が None でないか」を代理に使っていた。
    #   この値は STRICT_MASK_FOR_ESTIMATED_PLACEMENT(既定False) の時しか
    #   埋まらないので既定では常にNone＝この経路は一度も動かない死にコードだった。
    #   Remix判定の代理としても意味を持たない値なので、実測ベースの判定を渡す。
    is_rmx_for_hybrid = is_rmx_measured
    hybrid_pro_segments = {
        i for i, (s, e, mv) in enumerate(seg_plan)
        if mv is None and _should_use_pro_for_weak_segment(
            s, e, music_dur, is_rmx_for_hybrid, same_source)
    }
    if hybrid_pro_segments:
        hybrid_sec = sum(seg_plan[i][1] - seg_plan[i][0]
                         for i in hybrid_pro_segments)
        print(f"  🧩 ハイブリッド同期: 波形一致区間は保持 / "
              f"後半の弱区間{len(hybrid_pro_segments)}個（計{hybrid_sec:.1f}秒）は局所Pro")
    seg_rates = [1.0] * len(seg_plan)
    if _content_align_used:
        # 区間末尾ズレ→内部で微伸縮: 各区間を、次区間のMV開始（最終区間はMV終端＝フィナーレ）に
        # 滑らかに着地するよう内部だけ伸縮。継ぎ目の小ジャンプを消し、最後はMVの終わりで終わる。
        for i, (s, e, mv) in enumerate(seg_plan):
            if mv is None:
                continue
            dur = e - s
            if dur < 1.0:
                continue
            is_last = (i == len(seg_plan) - 1)
            if is_last:
                continue                         # 最終区間は等速のまま（無理にフィナーレへ着地させない）
            nxt = seg_plan[i+1][2] if seg_plan[i+1][2] is not None else vid_dur
            span = nxt - mv                      # この区間でカバーすべきMVの長さ
            if span <= 0.1:
                continue
            r = span / dur
            # ★伸縮の上限は「別テンポ音源かどうか」で変える。
            #   Remixはテンポ自体が違うので、ある程度の伸縮は正当な補正になる。
            #   一方 原曲・Edit系（同一音源のはず）で大きく伸ばす必要が出るのは、
            #   そもそも対応が取れていないサイン。無理に帳尻を合わせると
            #   映像がスローになり口も合わなくなる。
            #   実例: Beat It で41秒長い別バージョンMVを掴んだ際、194秒の区間を
            #         ×1.144（14%）引き伸ばして28秒のズレを吸収し、全編破綻した。
            #   実測では ×1.015〜×1.030 は正常に働いていたので、原曲系は6%を上限とし、
            #   超える区間は補正を諦める（等速のまま＝ズレは継ぎ目に残すが映像は壊れない）。
            _lo, _hi = (0.85, 1.18) if is_rmx_measured else (0.94, 1.06)
            # ★この区間の中でMVの速さを実測できているなら、それを使う。
            #   「次の区間の頭に着地するように伸縮する」は、区間の長さと
            #   次の区間までのMVの長さが合わない理由を全部テンポ差だと見なす処理。
            #   だが合わない理由が「MVの途中に曲に無い場面が挟まっている」（構成の違い）
            #   の時は、区間の中はテンポが同じで、区間の変わり目で一気にズレるだけ。
            #   そこを伸縮すると、合っていた区間をわざわざ遅く／速くしてしまう。
            #   実例: 2026-11-16「One Night Carnival - 2013」
            #     曲2.0〜210.7秒 → MV10.2秒〜（ズレ+8.2秒で一定）、次の区間はズレ+15.4秒。
            #     MV側に7.2秒ぶん余分な場面があるだけなのに「末尾ズレ +7.2秒 →
            #     内部で×1.034 伸縮」と208秒ぶんを3.4%速回しし、口が曲の進行とともに
            #     ずれていって3分半で7秒ズレた（テンポ探索は ×1.000・一直線度71%＝
            #     曲の71%が同じズレ、と正しく出ていた）。
            #   区間が長いほど同じ秒数のズレが小さい割合に見えるので、
            #   「6%以内なら伸縮」という判定は、長くてよく合っている区間ほど誤って通る。
            _meas = _CONTENT_ALIGN_SLOPES.get(round(float(s), 2))
            if _meas is not None:
                if abs(_meas - 1.0) > 0.004 and _lo <= _meas <= _hi:
                    seg_rates[i] = _meas
                    print(f"  📐 区間{i} はMVの速さを実測 ×{_meas:.3f} → その速さで再生します")
                elif abs(r - 1.0) > 0.015:
                    print(f"  ⏸ 区間{i} 末尾ズレ {span - dur:+.1f}秒 は、区間内の速さが"
                          f"曲と同じ（実測×{_meas:.3f}）なので構成の違いと判断 → 伸縮しません")
                continue
            if _lo <= r <= _hi and abs(r - 1.0) > 0.015:   # 中間区間の継ぎ目だけ小補正
                seg_rates[i] = r
                print(f"  🩹 区間{i} 末尾ズレ {span - dur:+.1f}秒 → 内部で×{r:.3f} 伸縮して補正")
            elif abs(r - 1.0) > 0.015 and not is_rmx_measured:
                print(f"  ⏭ 区間{i} 末尾ズレ {span - dur:+.1f}秒（×{r:.3f}）は"
                      f"大きすぎるため補正しません（MVが別バージョンの可能性）")


    # ★プランの最後が曲の終わりに少しだけ届いていない時は、最後の区間を伸ばして埋める。
    #   どのプラン（波形/クロマ/音内容）でも、端数が抜けると最後の総フレーム数チェックで
    #   全編が安全背景に差し替わってしまう。2秒以内の端数なら最後の区間の続きで十分
    #   （MVが尽きる場合は下の処理が尽きた分だけ口元なし映像で埋める）。
    if seg_plan:
        _ls, _le, _lmv = seg_plan[-1]
        if 0.0 < (music_dur - _le) <= 2.0:
            seg_plan = list(seg_plan[:-1]) + [(_ls, music_dur, _lmv)]
    seg_files = []
    for si, (s, e, mv) in enumerate(seg_plan):
        dur = e - s
        # 秒数の短さで切らず、全体タイムライン上で1枚以上を担当する
        # 区間は必ず描画する。これで後続人物映像の前詰めを防ぐ。
        if dur <= 0.0:
            continue
        target_frames = _hybrid_segment_frame_count(s, e)
        if target_frames <= 0:
            continue
        out_seg = tmp_dir / f"seg_{si:03d}.mp4"
        out_seg.unlink(missing_ok=True)
        if mv is None:
            pro_ok = False
            if si in hybrid_pro_segments:
                pro_ok = _try_pro_lipsync_segment(
                    music_path, video_path, out_seg, tmp_dir,
                    s, e, music_dur)
            if not pro_ok:
                make_safe_no_mouth_filler_segment(
                    video_path, dur, out_seg, tmp_dir,
                    frame_count=target_frames)
        else:
            # MVの該当箇所を切り出し。rで内部伸縮する場合は「消費するMV秒 = r*dur」で判定する。
            r = seg_rates[si]
            avail = max(0.0, vid_dur - mv)
            src_want = max(0.1, r * dur)          # この区間が消費すべきMV秒
            if avail < 0.5:
                make_safe_no_mouth_filler_segment(
                    video_path, dur, out_seg, tmp_dir,
                    frame_count=target_frames)
            elif src_want <= avail + 0.05:
                # rで伸縮すればMV内に収まる（r=1なら等速）
                if abs(r - 1.0) > 0.002:
                    vf = _hybrid_exact_frame_filter(
                        f"setpts=PTS/{r:.6f},{VF_NORM}", target_frames)
                    run(["ffmpeg","-y","-ss",f"{mv:.3f}","-t",f"{src_want:.3f}","-i",str(video_path),
                         "-vf",vf,*ENC_ARGS,"-an",
                         "-frames:v",str(target_frames),str(out_seg)])
                else:
                    vf = _hybrid_exact_frame_filter(VF_NORM, target_frames)
                    run(["ffmpeg","-y","-ss",f"{mv:.3f}","-i",str(video_path),
                         "-t",f"{dur:.3f}","-vf",vf,*ENC_ARGS,"-an",
                         "-frames:v",str(target_frames),str(out_seg)])
            else:
                # rで伸縮してもMVが足りない → 使える分を出し、残りを埋める
                out_v_dur = avail / r             # 出力での長さ
                split_t = min(e, s + out_v_dur)
                part_v_frames = max(
                    1, int(round(split_t * HYBRID_PRO_OUTPUT_FPS))
                    - int(round(s * HYBRID_PRO_OUTPUT_FPS)))
                part_v_frames = min(target_frames - 1, part_v_frames)
                rest_frames = max(1, target_frames - part_v_frames)
                part_v = tmp_dir / f"seg_{si:03d}_v.mp4"
                part_v.unlink(missing_ok=True)
                if abs(r - 1.0) > 0.002:
                    vf = _hybrid_exact_frame_filter(
                        f"setpts=PTS/{r:.6f},{VF_NORM}", part_v_frames)
                    run(["ffmpeg","-y","-ss",f"{mv:.3f}","-t",f"{avail:.3f}","-i",str(video_path),
                         "-vf",vf,*ENC_ARGS,"-an",
                         "-frames:v",str(part_v_frames),str(part_v)])
                else:
                    vf = _hybrid_exact_frame_filter(VF_NORM, part_v_frames)
                    run(["ffmpeg","-y","-ss",f"{mv:.3f}","-i",str(video_path),
                         "-t",f"{avail:.3f}","-vf",vf,*ENC_ARGS,"-an",
                         "-frames:v",str(part_v_frames),str(part_v)])
                rest = rest_frames / HYBRID_PRO_OUTPUT_FPS
                part_f = tmp_dir / f"seg_{si:03d}_f.mp4"
                part_f.unlink(missing_ok=True)
                # 対応MVが尽きた時点から先は同期を証明できない。
                # content-align採用時も任意の人物カットへ戻さず、口元なし認証を通す。
                make_safe_no_mouth_filler_segment(
                    video_path, rest, part_f, tmp_dir,
                    frame_count=rest_frames)
                if (_video_has_exact_frames(part_v, part_v_frames)
                        and _video_has_exact_frames(part_f, rest_frames)):
                    lst = tmp_dir / f"seg_{si:03d}_l.txt"
                    with open(lst, "w") as f:
                        f.write(f"file '{part_v}'\nfile '{part_f}'\n")
                    run(["ffmpeg","-y","-f","concat","-safe","0",
                         "-i",str(lst),"-c","copy",str(out_seg)])
        # どの映像生成失敗も区間削除にしない。削除すると後続の人物映像が
        # 音声より前詰めされるため、同じ整数枚数の映像で置き換える。
        # 映像はMVの中からしか出さない方針なので、まずMVをループさせて埋め、
        # それも無理な時だけ最後の砦として非人物背景にする。
        if not _video_has_exact_frames(out_seg, target_frames):
            out_seg.unlink(missing_ok=True)
            _filled = False
            if FILLER_SHOW_MV_INSTEAD_OF_ABSTRACT:
                try:
                    _filled = _render_mv_loop_fill(
                        video_path, out_seg, target_frames)
                except (Exception, SystemExit):
                    _filled = False
            if not _filled:
                make_abstract_no_mouth_segment(
                    target_frames / HYBRID_PRO_OUTPUT_FPS, out_seg,
                    frame_count=target_frames)
        if _video_has_exact_frames(out_seg, target_frames):
            seg_files.append(out_seg)
        else:
            # 区間を省略して後続人物映像を前詰めするくらいなら、曲自体を
            # 失敗扱いにする。安全背景も作れない環境で人物へ戻らない。
            raise RuntimeError(f"安全映像を生成できませんでした: {s:.3f}-{e:.3f}s")

    _stage("同期プラン作成")
    print(f"\n🔗 結合・合成中...")
    combined = tmp_dir / "combined.mp4"
    if len(seg_files) == 1:
        shutil.copy(seg_files[0], combined)
    else:
        concat_segments(seg_files, combined, tmp_dir)

    # 連結が一部だけ成功したケースも後続映像を前詰めするため不採用。
    expected_full_frames = max(
        1, int(round(music_dur * HYBRID_PRO_OUTPUT_FPS)))
    combined_frames = _decoded_video_frame_count(combined) if combined.exists() else None
    if combined_frames != expected_full_frames:
        print(f"  ⚠️ 連結枚数が不一致（{combined_frames} / {expected_full_frames} frames）"
              " → 全編を安全背景へ置換")
        combined.unlink(missing_ok=True)
        make_safe_no_mouth_filler_segment(
            video_path, music_dur, combined, tmp_dir,
            frame_count=expected_full_frames)

    if not _video_has_exact_frames(combined, expected_full_frames):
        raise RuntimeError("全編の安全映像を予定フレーム数で生成できませんでした")

    combined = ensure_video_length(
        combined, music_dur, video_path, tmp_dir, safe_no_mouth=True)

    if not _video_has_exact_frames(combined, expected_full_frames):
        raise RuntimeError("音声合成前の映像フレーム数が一致しません")

    Path(output_path).unlink(missing_ok=True)
    run(["ffmpeg","-y",
         "-i",str(combined),"-i",str(music_path),
         "-map","0:v:0","-map","1:a:0",
         "-c:v","copy","-c:a","aac","-b:a","320k",
         "-frames:v",str(expected_full_frames),
         "-t",f"{music_dur:.3f}","-movflags","+faststart",
         str(output_path)])

    if (not _video_has_exact_frames(output_path, expected_full_frames)
            or not _has_av_streams(output_path)):
        Path(output_path).unlink(missing_ok=True)
        raise RuntimeError("最終出力が途中欠け、または映像/音声ストリーム不足です")

    mb = output_path.stat().st_size / 1024 / 1024
    out_dur = get_duration(output_path)
    print(f"  ✅ 完成: {output_path.name} ({mb:.1f} MB / {out_dur:.2f}秒 = 音声{music_dur:.2f}秒)")

# ============================================================
# Remix カット編集モード
#   前提: 同期が最優先。通常同期(process_with_youtube)が破綻した時だけここに来る。
#   方針: 歌詞ズレを避けリリックビデオは不使用。フェス映像も使わない。
#         「その曲の関連動画」(ライブ/別バージョンMV)を集めて
#         原曲MVと混ぜ、ビートに合わせてカット編集する。
#   解析: HPSS分離 + ダウンビート補正 + 小節グリッドスナップ
# ============================================================

def download_yt_video(url, out_path):
    """yt-dlpで動画1本DL。失敗理由も表示する。成功時パス、失敗時None。"""
    if not url or "watch?v=" not in url:
        print(f"        yt-dlp: 無効なURL: {url!r}")
        return None
    r = ytdlp_run([
        "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]",
        "--no-playlist", "--merge-output-format", "mp4",
        "-o", str(out_path), url
    ], capture_output=True, text=True, errors="replace")
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    cands = list(out_path.parent.glob(out_path.stem + ".*"))
    if cands:
        return cands[0]
    for line in r.stderr.splitlines():
        if "ERROR" in line or "error" in line.lower():
            print(f"        yt-dlp: {line.strip()}")
            break
    return None

def collect_related_videos(artist, core_song, mv_url, tmp_dir):
    """
    その曲の関連動画を集める: ライブ映像・別バージョンMV。
    各カテゴリ1本ずつ、DL成功したものだけリストで返す。
    mv_url は原曲MVのURL（重複回避用）。
    戻り値: [Path, ...]（0本もありうる）
    """
    rdir = tmp_dir / "related_dl"; rdir.mkdir(exist_ok=True)
    mv_id = ""
    if mv_url and "watch?v=" in mv_url:
        mv_id = mv_url.split("watch?v=")[-1].split("&")[0]

    # カテゴリごとの検索クエリ（原曲名＋アーティストで探す）
    base = f"{artist} {core_song}".strip() if artist else core_song
    categories = [
        ("ライブ",   [f"{base} live", f"{base} live performance"]),
        ("別MV",     [f"{base} official video", f"{base}"]),
    ]

    collected = []
    used_ids = {mv_id} if mv_id else set()
    for label, queries in categories:
        got = False
        for q in queries:
            if got: break
            for r in search_youtube_mv(q, n=5):
                rid = r.get("id")
                if not rid or rid in used_ids:
                    continue
                # リリックビデオは歌詞がズレるので除外（タイトルにlyric/歌詞を含むもの）
                tl = r.get("title", "").lower()
                if any(kw in tl for kw in ("lyric", "lyrics", "歌詞", "lyric video")):
                    continue
                # 極端に長い動画(30分超)は配信アーカイブ等の可能性が高いので除外
                try:
                    dur = float(r.get("duration") or 0)
                except (ValueError, TypeError):
                    dur = 0
                if dur > 1800:
                    continue
                lurl = f"https://www.youtube.com/watch?v={rid}"
                out = rdir / f"rel_{label}_{rid}.mp4"
                print(f"     [{label}] {r['title']}")
                p = download_yt_video(lurl, out)
                if p:
                    collected.append(p)
                    used_ids.add(rid)
                    got = True
                    break
        if not got:
            print(f"     [{label}] 取得できず（スキップ）")
    return collected

def analyze_remix_blocks(music_path, music_dur):
    """
    HPSS分離 + ダウンビート補正 + 小節グリッドで楽曲を解析。
    戻り値: (bar_times[小節境界の秒リスト], bar_perc[各小節のドラム音圧0-1], norm_bpm)
    HPSSに失敗した場合は通常RMS + 等間隔グリッドにフォールバック。
    """
    try:
        import librosa
        sr = 22050
        y, _ = librosa.load(str(music_path), sr=sr, mono=True)

        y_h, y_p = librosa.effects.hpss(y)
        # オンセット強度（ドラムの打点）を計算してビート検出の基礎にする
        onset_env = librosa.onset.onset_strength(y=y_p, sr=sr)
        tempo, beats = librosa.beat.beat_track(y=y_p, sr=sr, onset_envelope=onset_env)
        bpm = float(tempo) if np.ndim(tempo) == 0 else float(tempo[0])

        # 実際の打点（オンセット）の時刻リスト。後で小節アタマをここにスナップする
        onset_frames = librosa.onset.onset_detect(y=y_p, sr=sr, onset_envelope=onset_env)
        onset_times = librosa.frames_to_time(onset_frames, sr=sr)

        norm_bpm = bpm if bpm > 0 else 120.0
        while norm_bpm > 160: norm_bpm /= 2
        while norm_bpm < 80:  norm_bpm *= 2

        beat_times = librosa.frames_to_time(beats, sr=sr)

        if len(beat_times) >= 8:
            # ダウンビート補正: 最初の4拍でドラムが最強の拍を1拍目に
            rms_per_beat = []
            for i in range(len(beat_times) - 1):
                s = int(beat_times[i] * sr); e = int(beat_times[i+1] * sr)
                seg = y_p[s:e]
                rms_per_beat.append(float(np.sqrt((seg**2).mean())) if len(seg) > 0 else 0.0)
            first4 = rms_per_beat[:4] if len(rms_per_beat) >= 4 else [0]
            downbeat_offset = int(np.argmax(first4))
            bar_times = list(beat_times[downbeat_offset::4])
        else:
            beat_len = 60.0 / norm_bpm
            bar = 4 * beat_len
            start = float(beat_times[0]) if len(beat_times) else 0.0
            n_bars = max(1, int((music_dur - start) / bar))
            bar_times = [start + i * bar for i in range(n_bars)]

        if not bar_times:
            bar_times = [0.0]

        # --- 小節アタマを実際の打点(オンセット)にスナップ ---
        # 検出ビートは実際のキックから数十msズレることがあるので、
        # 各小節アタマを近傍(±60ms)の最寄り打点に吸着させてカットのキレを出す
        if len(onset_times) > 0:
            snapped = []
            for bt in bar_times:
                cand = onset_times[np.argmin(np.abs(onset_times - bt))]
                if abs(cand - bt) <= 0.060:   # 60ms以内なら打点に吸着
                    snapped.append(float(cand))
                else:
                    snapped.append(float(bt))  # 近くに打点がなければ元のまま
            # 単調増加を保証（重複・逆転を除去）
            bar_times = []
            for t in snapped:
                if not bar_times or t > bar_times[-1] + 0.05:
                    bar_times.append(t)

        if bar_times[-1] < music_dur:
            bar_times.append(music_dur)

        bar_perc = []
        for i in range(len(bar_times) - 1):
            s = int(bar_times[i] * sr); e = int(bar_times[i+1] * sr)
            seg = y_p[s:e]
            bar_perc.append(float(np.sqrt((seg**2).mean())) if len(seg) > 0 else 0.0)
        peak = max(bar_perc) if bar_perc and max(bar_perc) > 0 else 1.0
        bar_perc = [v / peak for v in bar_perc]
        return bar_times, bar_perc, norm_bpm

    except Exception as ex:
        print(f"     ⚠️  HPSS解析失敗（{ex}）→ 通常RMSにフォールバック")
        mono = wav_to_array_path(music_path, sr=11025)
        fb2, beat_len, bpm2, _ = get_song_grid(music_path, mono, 11025)
        nb = bpm2
        while nb > 160: nb /= 2
        while nb < 80:  nb *= 2
        beat_len = 60.0 / nb
        bar = 4 * beat_len
        n_bars = max(1, int((len(mono)/11025 - fb2) / bar))
        bar_times = [fb2 + i * bar for i in range(n_bars)]
        if bar_times[-1] < music_dur:
            bar_times.append(music_dur)
        bar_perc = []
        for i in range(len(bar_times) - 1):
            s = int(bar_times[i] * 11025); e = int(bar_times[i+1] * 11025)
            seg = mono[s:e]
            bar_perc.append(float(np.sqrt((seg**2).mean())) if len(seg) > 0 else 0.0)
        peak = max(bar_perc) if bar_perc and max(bar_perc) > 0 else 1.0
        bar_perc = [v / peak for v in bar_perc]
        return bar_times, bar_perc, nb

def find_vocal_matches(remix_y, orig_y, sr, chunk_sec=4.0):
    """
    ボーカルベースの部分一致検索（構成組み替え対応・安全弁つき）。
    戻り値: [{"r_start","r_end","o_start"(or None),"speed","conf"}, ...]
    """
    import librosa
    from scipy.signal import correlate
    remix_h, _ = librosa.effects.hpss(remix_y)
    orig_h, _  = librosa.effects.hpss(orig_y)

    bpm_r, _ = librosa.beat.beat_track(y=remix_y, sr=sr)
    bpm_o, _ = librosa.beat.beat_track(y=orig_y, sr=sr)
    bpm_r = float(bpm_r) if np.ndim(bpm_r)==0 else float(bpm_r[0])
    bpm_o = float(bpm_o) if np.ndim(bpm_o)==0 else float(bpm_o[0])
    speed_ratio = bpm_r/bpm_o if bpm_o > 0 else 1.0

    try:
        orig_h_stretched = librosa.effects.time_stretch(orig_h, rate=speed_ratio)
    except Exception:
        orig_h_stretched = orig_h

    chunk_samples = int(chunk_sec*sr)
    matches = []

    # 安全弁1: 全体の最大RMSで足切りライン
    rms_all = [np.sqrt(np.mean(remix_h[i:i+chunk_samples]**2))
               for i in range(0, len(remix_h), chunk_samples)
               if len(remix_h[i:i+chunk_samples]) > 0]
    max_rms = max(rms_all) if rms_all else 1.0

    for i in range(0, len(remix_h), chunk_samples):
        chunk = remix_h[i:i+chunk_samples]
        if len(chunk) < sr: break
        rs = i/sr; re_ = (i+len(chunk))/sr
        chunk_rms = np.sqrt(np.mean(chunk**2))

        # 安全弁1: ボーカルが小さい区間はVJモード
        if chunk_rms < max_rms * 0.15:
            matches.append({"r_start":rs,"r_end":re_,"o_start":None,"speed":speed_ratio,"conf":0.0})
            continue

        try:
            corr = correlate(orig_h_stretched, chunk, mode='valid')
            pk = int(np.argmax(corr))
            # 安全弁2: ピークの鋭さ（2番目に高いピークと比べて明確か）
            radius = int(sr*1.5)
            masked = corr.copy()
            masked[max(0,pk-radius):min(len(masked),pk+radius)] = 0
            peak_val = float(corr[pk])
            second = float(np.max(masked)) if len(masked)>0 else 0.0
            orig_slice = orig_h_stretched[pk:pk+len(chunk)]
            norm = (np.linalg.norm(orig_slice)*np.linalg.norm(chunk)) + 1e-9
            conf = peak_val / norm
        except Exception:
            conf = 0.0; pk = 0; peak_val = 0.0; second = 1.0

        if conf > 0.35 and (peak_val > second*1.25):
            orig_start = (pk/sr) * speed_ratio
            matches.append({"r_start":rs,"r_end":re_,"o_start":orig_start,"speed":speed_ratio,"conf":float(conf)})
        else:
            matches.append({"r_start":rs,"r_end":re_,"o_start":None,"speed":speed_ratio,"conf":float(conf)})

    # 安全弁4: 連続するチャンクの結合（長回し優先）
    merged = []
    for m in matches:
        if not merged:
            merged.append(m); continue
        prev = merged[-1]
        if prev["o_start"] is not None and m["o_start"] is not None:
            expected = prev["o_start"] + (prev["r_end"]-prev["r_start"])
            if abs(m["o_start"]-expected) < 0.5:
                prev["r_end"] = m["r_end"]; continue
        if prev["o_start"] is None and m["o_start"] is None:
            prev["r_end"] = m["r_end"]; continue
        merged.append(m)
    return merged

def get_vj_effect_filter(bar_times, start_sec, end_sec):
    """セグメント区間内の小節頭でフラッシュ（明るさ）を発生させるFFmpegフィルタ文字列。
    ※zoompanは時刻ベースの式(between/t)を扱えずffmpegでエラーになるため不使用。
      明るさ(eq brightness)のみ時刻ベースで動くのでフラッシュだけ採用。"""
    beats_in_seg = [t - start_sec for t in bar_times if start_sec <= t < end_sec]
    if not beats_in_seg:
        return ""
    conds = "+".join([f"between(t,{t:.3f},{t+0.10:.3f})" for t in beats_in_seg])
    eq = f"eq=brightness='if({conds},0.18,0.0)'"
    return eq

def make_hybrid_vj_remix(music_path, mv_path, mv_url, loop_path, output_path, tmp_dir):
    """
    ハイブリッドVJ方式（Gemini提案）:
      チャンク単位でボーカル一致を判定し、
      ・一致(信頼度>0.35) → リップシンクモード（原曲MVをBPM比でストレッチ）
      ・不一致/ドロップ   → VJフラッシュモード（速いカット＋ズーム/フラッシュ）
    """
    import librosa, random as _r
    print(f"\n  🎛  ハイブリッドVJモード（実験）")
    music_dur = get_audio_duration_accurate(music_path)
    sr = 22050

    # 原曲MVの音声を抽出（リップシンク照合用）
    orig_wav = tmp_dir / "orig_for_match.wav"
    run(["ffmpeg","-y","-i",str(mv_path),"-ar",str(sr),"-ac","1",str(orig_wav)])
    try:
        remix_y, _ = librosa.load(str(music_path), sr=sr, mono=True)
        orig_y,  _ = librosa.load(str(orig_wav),  sr=sr, mono=True)
    except Exception as ex:
        print(f"  ⚠️  音声読み込み失敗（{ex}）→ 通常カット編集にフォールバック")
        return make_plain_mv_sync(mv_path, music_path, output_path, tmp_dir)

    # 小節グリッド（エフェクトのキックタイミング用）
    bar_times, bar_perc, norm_bpm = analyze_remix_blocks(music_path, music_dur)
    beat_len = 60.0/norm_bpm if norm_bpm > 0 else 0.5

    print(f"  🔬 ボーカル一致を解析中（チャンク照合）...")
    matches = find_vocal_matches(remix_y, orig_y, sr, chunk_sec=4.0)
    n_lip = sum(1 for m in matches if m["o_start"] is not None)
    print(f"     セグメント {len(matches)}個中 リップシンク採用 {n_lip}個 / VJ {len(matches)-n_lip}個")
    if matches:
        confs = [m["conf"] for m in matches]
        print(f"     信頼度: 平均 {sum(confs)/len(confs):.3f} / 最大 {max(confs):.3f}")

    # VJモード(リップシンク不採用)の長いセグメントは2拍ごとに刻んでカットアップにする。
    # リップシンク採用セグメントは口パクを保つため刻まず長回しのまま。
    cut_unit = beat_len * 2  # 2拍ごと
    expanded = []
    for m in matches:
        seg_len = m["r_end"] - m["r_start"]
        if m["o_start"] is None and seg_len > cut_unit * 1.5:
            # VJモード長尺 → cut_unitごとに分割
            t = m["r_start"]
            while t < m["r_end"] - 0.05:
                te = min(t + cut_unit, m["r_end"])
                expanded.append({"r_start": t, "r_end": te, "o_start": None,
                                 "speed": m["speed"], "conf": m["conf"]})
                t = te
        else:
            expanded.append(m)
    matches = expanded
    print(f"     カットアップ展開後: {len(matches)}カット（2拍刻み）")

    mv_dur = get_duration(mv_path) if mv_path else 0
    seg_files = []
    for si, m in enumerate(matches):
        rs = m["r_start"]; re_ = m["r_end"]; orig_start = m["o_start"]; ratio = m["speed"]
        seg_dur = re_ - rs
        if seg_dur < 0.2: continue
        out_seg = tmp_dir / f"hyb_{si:03d}.mp4"

        if orig_start is not None and mv_dur > 0.5:
            # リップシンクモード: 原曲MVの該当箇所をBPM比でストレッチ
            src_len = seg_dur * ratio  # ストレッチ前の原曲尺
            ss = min(max(0.0, orig_start), max(0.0, mv_dur - src_len - 0.1))
            pts = 1.0 / ratio if ratio > 0 else 1.0
            print(f"     [{rs:5.1f}〜] 🎤 リップシンク (MV {orig_start:5.1f}s, x{ratio:.2f})")
            vf = f"setpts={pts:.4f}*PTS,{VF_NORM}"
            run(["ffmpeg","-y","-ss",f"{ss:.3f}","-i",str(mv_path),
                 "-t",f"{src_len:.3f}","-vf",vf,*ENC_ARGS,"-an",str(out_seg)])
        else:
            # VJモード: MVのランダム位置を切り出し（エフェクトなし・シンプルなカット）
            if mv_dur > seg_dur + 1:
                ss = _r.uniform(0, mv_dur - seg_dur - 0.5)
            else:
                ss = 0.0
            run(["ffmpeg","-y","-ss",f"{ss:.3f}","-i",str(mv_path),
                 "-t",f"{seg_dur:.3f}","-vf",VF_NORM,*ENC_ARGS,"-an",str(out_seg)])

        if out_seg.exists() and out_seg.stat().st_size > 0:
            seg_files.append(out_seg)

    if not seg_files:
        print(f"  ⚠️  セグメント生成失敗 → 通常カット編集にフォールバック")
        return make_plain_mv_sync(mv_path, music_path, output_path, tmp_dir)

    print(f"\n  🔗 結合・合成中...")
    combined = tmp_dir / "hyb_combined.mp4"
    if len(seg_files) == 1:
        shutil.copy(seg_files[0], combined)
    else:
        concat_segments(seg_files, combined, tmp_dir)
    _pad_src = mv_path if (mv_path and get_duration(mv_path) > 0.5) else Path("__NOFILL__")
    combined = ensure_video_length(combined, music_dur, _pad_src, tmp_dir)
    run(["ffmpeg","-y","-i",str(combined),"-i",str(music_path),
         "-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac","-b:a","320k",
         "-t",f"{music_dur:.3f}","-movflags","+faststart",str(output_path)])
    mb = output_path.stat().st_size/1024/1024
    print(f"  ✅ 完成: {output_path.name} ({mb:.1f} MB)")

def analyze_video_bpm(video_path):
    """動画の音声からBPMを検出する。音声無し/失敗時はEDM標準の128.0を返す。"""
    try:
        import librosa
        cmd = ["ffmpeg","-y","-i",str(video_path),"-t","40","-ac","1","-ar","22050","-f","wav","-"]
        r = subprocess.run(cmd, capture_output=True)
        if not r.stdout:
            return 128.0
        import io, soundfile as sf
        try:
            y, srr = sf.read(io.BytesIO(r.stdout))
            y = y.astype(np.float32)
            if srr != 22050:
                y = librosa.resample(y, orig_sr=srr, target_sr=22050)
        except Exception:
            # soundfileで読めない時はnumpyで生PCM化（wavヘッダ44byte想定）
            raw = np.frombuffer(r.stdout[44:], dtype=np.int16).astype(np.float32)/32768.0
            y = raw
        if y.size == 0 or np.max(np.abs(y)) < 0.01:
            return 128.0
        tempo, _ = librosa.beat.beat_track(y=y, sr=22050)
        bpm = float(tempo) if np.ndim(tempo)==0 else float(tempo[0])
        if bpm < 60 or bpm > 200:
            return 128.0
        return bpm
    except Exception:
        return 128.0

def make_remix_cut(music_path, mv_path, mv_url, loop_path, output_path, tmp_dir):
    """
    Remix用 2デッキ・スイッチング方式（細切れ禁止・音ズレ防止）。
      Deck A = 原曲MV（そのまま長回し）… 静かな区間
      Deck B = フェス映像(BPM同期) + 関連動画(ライブ/別MV) をランダム … 激しい区間
    セグメントは4〜8小節の長いブロック単位。1〜2秒の細切れはしない。
    """
    import random as _r
    print(f"\n  🎛  2デッキVJモード（Deck A=原曲MV / Deck B=関連動画・ライブ）")
    music_dur = get_audio_duration_accurate(music_path)
    tags = get_metadata(music_path)
    title  = tags.get("title", "")
    artist = tags.get("artist", tags.get("album_artist", ""))
    full_name = f"{artist} {title}".strip() if (artist or title) else music_path.stem
    core_artist, core_song = extract_core_title(artist, title, full_name)

    # --- Deck B素材を集める: 関連動画(ライブ/別MV)のみ。フェス映像は使わない ---
    related = []
    ca = (core_artist or "").strip()
    if len(ca) >= 2:
        print(f"  🔍 関連動画を収集中（{core_artist} {core_song}）...")
        related = collect_related_videos(core_artist, core_song, mv_url, tmp_dir) or []
        if related:
            print(f"     ✅ 関連動画 {len(related)}本 取得")
    else:
        print(f"  ⚠️  アーティスト名不明 → 関連動画はスキップ")

    # Deck B候補リスト = 関連動画のみ（フェス映像は廃止）
    deckB = []  # (path, is_festival)  ※is_festivalは常にFalse
    for rv in related:
        deckB.append((rv, False))
    if not deckB:
        print(f"     ℹ️  関連動画なし → ドロップ区間も原曲MVの別シーンで構成")

    # --- HPSS + ダウンビート補正 + 小節グリッド解析 ---
    print(f"\n  📊 HPSS解析中（ドラム成分で構成を判定）...")
    bar_times, bar_perc, norm_bpm = analyze_remix_blocks(music_path, music_dur)
    n_bars = len(bar_perc)
    if n_bars < 2:
        print(f"  ⚠️  小節解析失敗 → 原曲MVで全編作成")
        make_plain_mv_sync(mv_path, music_path, output_path, tmp_dir); return

    median_perc = float(np.median(bar_perc)) if bar_perc else 0.5
    # 激しい/静か の判定閾値（中央値以上を「激しい=Deck B」とする）
    DROP_TH = median_perc

    song_bpm = norm_bpm
    fest_speed = {}  # フェス廃止につき未使用

    # --- 4〜8小節のマクロブロックに分割 ---
    MIN_BARS = 4
    blocks = []  # (t_start, t_end, is_drop)
    bi = 0
    while bi < n_bars:
        be = min(bi + MIN_BARS, n_bars)
        block_perc = float(np.mean(bar_perc[bi:be]))
        t_s = bar_times[bi]
        t_e = bar_times[be] if be < len(bar_times) else music_dur
        is_drop = block_perc >= DROP_TH
        blocks.append([t_s, t_e, is_drop])
        bi = be

    # 同じ種別が続くブロックは結合（最大8小節相当まで長回し）
    merged = []
    for blk in blocks:
        if merged and merged[-1][2] == blk[2] and (merged[-1][1]-merged[-1][0]) < (8*4*60.0/song_bpm):
            merged[-1][1] = blk[1]
        else:
            merged.append(blk)

    print(f"  🎬 構成（{len(merged)}ブロック・最小{MIN_BARS}小節、BPM {song_bpm:.1f}）:")
    for t_s, t_e, is_drop in merged:
        lbl = "⚡Deck B(関連動画/MV)" if is_drop else "🎬 Deck A(原曲MV)"
        print(f"     {t_s:6.1f}〜{t_e:6.1f}秒 : {lbl}")

    # --- セグメント切り出し ---
    mv_dur = get_duration(mv_path) if mv_path else 0
    seg_files = []
    mv_pos = 0.0
    deckB_pos = {}   # 素材ごとの再生位置
    deckB_turn = 0

    for si, (t_s, t_e, is_drop) in enumerate(merged):
        seg_dur = t_e - t_s
        if seg_dur < 0.3: continue
        out_seg = tmp_dir / f"deck_{si:03d}.mp4"

        use_deckB = is_drop and deckB
        if use_deckB:
            # Deck B: 関連動画（ライブ/別MV）を順にローテーション。等速で長回し
            src_path, _ = deckB[deckB_turn % len(deckB)]
            deckB_turn += 1
            src_dur = get_duration(src_path)
            key = str(src_path)
            pos = deckB_pos.get(key, 0.0)
            if src_dur > 0.5:
                if pos + seg_dur > src_dur: pos = 0.0
                ss = min(pos, max(0.0, src_dur - seg_dur - 0.1))
                run(["ffmpeg","-y","-ss",f"{ss:.3f}","-i",str(src_path),
                     "-t",f"{seg_dur:.3f}","-vf",VF_NORM,*ENC_ARGS,"-an",str(out_seg)])
                deckB_pos[key] = pos + seg_dur
            else:
                # 関連動画が壊れていた → 原曲MVの別シーンで埋める（フェスは使わない）
                if mv_path and mv_dur > 0.5:
                    if mv_pos + seg_dur > mv_dur: mv_pos = 0.0
                    ss = min(mv_pos, max(0.0, mv_dur - seg_dur - 0.1))
                    run(["ffmpeg","-y","-ss",f"{ss:.3f}","-i",str(mv_path),
                         "-t",f"{seg_dur:.3f}","-vf",VF_NORM,*ENC_ARGS,"-an",str(out_seg)])
                    mv_pos += seg_dur
                else:
                    run(["ffmpeg","-y","-f","lavfi",
                     "-i",f"color=c=black:s=1280x720:d={seg_dur:.3f}:r=30",
                     *ENC_ARGS,"-an",str(out_seg)])
        else:
            # Deck A: 原曲MVを順に長回し（等速・エフェクトなし）
            if mv_path and mv_dur > 0.5:
                if mv_pos + seg_dur > mv_dur: mv_pos = 0.0
                ss = min(mv_pos, max(0.0, mv_dur - seg_dur - 0.1))
                run(["ffmpeg","-y","-ss",f"{ss:.3f}","-i",str(mv_path),
                     "-t",f"{seg_dur:.3f}","-vf",VF_NORM,*ENC_ARGS,"-an",str(out_seg)])
                mv_pos += seg_dur
            else:
                run(["ffmpeg","-y","-f","lavfi",
                     "-i",f"color=c=black:s=1280x720:d={seg_dur:.3f}:r=30",
                     *ENC_ARGS,"-an",str(out_seg)])

        if out_seg.exists() and out_seg.stat().st_size > 0:
            seg_files.append(out_seg)

    if not seg_files:
        print(f"  ⚠️  セグメント生成失敗 → 原曲MVで代用")
        make_plain_mv_sync(mv_path, music_path, output_path, tmp_dir); return

    print(f"\n  🔗 結合・合成中...")
    combined = tmp_dir / "deck_combined.mp4"
    if len(seg_files) == 1:
        shutil.copy(seg_files[0], combined)
    else:
        concat_segments(seg_files, combined, tmp_dir)
    _pad_src = mv_path if (mv_path and get_duration(mv_path) > 0.5) else Path("__NOFILL__")
    combined = ensure_video_length(combined, music_dur, _pad_src, tmp_dir)
    run(["ffmpeg","-y","-i",str(combined),"-i",str(music_path),
         "-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac","-b:a","320k",
         "-t",f"{music_dur:.3f}","-movflags","+faststart",str(output_path)])
    mb = output_path.stat().st_size/1024/1024
    print(f"  ✅ 完成: {output_path.name} ({mb:.1f} MB)")


def _onset_env_fine(audio, sr=11025, hop=128):
    nperseg = 1024
    f, t, Z = stft(audio, fs=sr, nperseg=nperseg, noverlap=nperseg-hop)
    mag = np.abs(Z)
    log_mag = np.log1p(mag * 100)
    flux = np.diff(log_mag, axis=1, prepend=log_mag[:,:1])
    onset = np.maximum(flux, 0).sum(axis=0)
    if onset.std() > 0:
        onset = (onset - onset.mean()) / onset.std()
    return onset, sr / hop

def detect_beat_len_precise(audio, sr=11025):
    """長距離自己相関+放物線補間で1拍の長さを高精度検出"""
    onset, fps = _onset_env_fine(audio, sr)
    onset = onset[:int(90*fps)]
    ac = correlate(onset, onset, mode='full', method='fft')[len(onset)-1:]
    min_lag = int(fps * 60 / 180)
    max_lag = int(fps * 60 / 70)
    beat_lag = int(np.argmax(ac[min_lag:max_lag])) + min_lag
    bpm = 60 * fps / beat_lag
    while bpm < 90: bpm *= 2
    while bpm >= 180: bpm /= 2
    beat_lag = fps * 60 / bpm

    # できるだけ長いラグ（最大256拍 or 解析範囲の8割）でピーク補間 → 誤差最小化
    m = min(256, int((len(ac) * 0.8) / beat_lag))
    m = max(16, m)
    target = int(beat_lag * m)
    if target + 2 < len(ac):
        w = max(2, int(beat_lag * 0.4))
        seg = ac[target-w : target+w]
        p = int(np.argmax(seg)) + target - w
        if 0 < p < len(ac)-1:
            y0, y1, y2 = ac[p-1], ac[p], ac[p+1]
            denom = (y0 - 2*y1 + y2)
            d = 0.5*(y0 - y2)/denom if abs(denom) > 1e-9 else 0
            p_precise = p + d
        else:
            p_precise = p
        beat_len = (p_precise / fps) / m
    else:
        beat_len = beat_lag / fps
    return beat_len, 60 / beat_len

def _find_first_beat(audio, sr=11025):
    onset, fps = _onset_env_fine(audio, sr)
    th = onset.max() * 0.3
    idx = int(np.argmax(onset > th))
    return idx / fps

def find_loop_candidates(audio, sr, beat_len, loop_bars=8, n_candidates=5):
    """曲全体からループに向いた区間の候補を複数返す [(秒, 類似度), ...]"""
    ch, fps = chroma_for_loop(audio, sr)
    L_frames = int(loop_bars * 4 * beat_len * fps)
    first = _find_first_beat(audio, sr)
    bar_frames = max(1, int(4 * beat_len * fps))

    limit = min(ch.shape[1] - 2*L_frames, int(ch.shape[1] * 0.8))
    scored = []
    t = int(first * fps)
    while t < limit:
        a = ch[:, t:t+L_frames].flatten()
        b = ch[:, t+L_frames:t+2*L_frames].flatten()
        c = float(np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
        scored.append((t / fps, c))
        t += bar_frames

    # スコア降順、ただし近接候補は除外して多様な位置を出す
    scored.sort(key=lambda x: -x[1])
    min_gap = loop_bars * 4 * beat_len
    picked = []
    for sec, c in scored:
        if all(abs(sec - p[0]) >= min_gap for p in picked):
            picked.append((sec, c))
        if len(picked) >= n_candidates:
            break
    # おすすめ = 最高スコアとほぼ同等(差0.03以内)の中で最も早い位置
    # （イントロループは曲の前半から取るのが自然）
    if picked:
        max_score = max(c for _, c in picked)
        near_best = [(s, c) for s, c in picked if c >= max_score - 0.03]
        best = min(near_best, key=lambda x: x[0])
    else:
        best = (first, 0.0)
    picked.sort(key=lambda x: x[0])
    return picked, best

def chroma_for_loop(audio, sr=11025, hop=2048):
    nperseg = 4096
    f, t, Z = stft(audio, fs=sr, nperseg=nperseg, noverlap=nperseg-hop)
    mag = np.abs(Z)
    ch = np.zeros((12, mag.shape[1]))
    for i, freq in enumerate(f):
        if freq < 60 or freq > 4000: continue
        midi = 69 + 12*np.log2(freq/440.0)
        ch[int(round(midi)) % 12] += mag[i]
    n = np.linalg.norm(ch, axis=0, keepdims=True); n[n==0]=1
    return ch/n, sr/hop

def read_serato_grid(path):
    """Seratoが書き込んだbeatgridタグを読む → (最初の拍の秒, BPM) or None"""
    try:
        import base64, struct
        r = subprocess.run(
            ["ffprobe","-v","quiet","-show_entries","format_tags=beatgrid",
             "-of","default=noprint_wrappers=1:nokey=1",str(path)],
            capture_output=True, text=True, errors="replace")
        b64 = "".join(r.stdout.split())
        if not b64: return None
        data = base64.b64decode(b64)
        idx = data.find(b"Serato BeatGrid\x00")
        if idx < 0: return None
        p = idx + len(b"Serato BeatGrid\x00") + 2  # バージョン2バイトスキップ
        count = struct.unpack(">I", data[p:p+4])[0]; p += 4
        if count < 1 or count > 1000: return None
        first_pos = None
        bpm = None
        for i in range(count):
            pos = struct.unpack(">f", data[p:p+4])[0]; p += 4
            if first_pos is None: first_pos = pos
            if i < count - 1:
                p += 4  # beats_till_next
            else:
                bpm = struct.unpack(">f", data[p:p+4])[0]; p += 4
        if bpm is None or bpm <= 0: return None
        return float(first_pos), float(bpm)
    except Exception:
        return None

def read_bpm_tag(path):
    """TBPM/bpm/tmpoタグを読む → float or None"""
    try:
        r = subprocess.run(
            ["ffprobe","-v","quiet","-show_entries",
             "format_tags=TBPM,bpm,tmpo,BPM",
             "-of","default=noprint_wrappers=1",str(path)],
            capture_output=True, text=True, errors="replace")
        for line in r.stdout.strip().splitlines():
            if "=" in line:
                v = line.split("=",1)[1].strip()
                try:
                    b = float(v)
                    if 40 < b < 300: return b
                except ValueError: continue
    except Exception:
        pass
    return None

def get_song_grid(music_path, mono, sr=11025):
    """
    曲のグリッド情報を取得: (最初の拍の秒, 1拍の長さ秒, BPM, ソース名)
    優先順位: Seratoタグ > BPMタグ+オンセット検出 > 完全自動検出
    """
    serato = read_serato_grid(music_path)
    if serato is not None:
        fb, bpm = serato
        # 90未満は倍に正規化（Seratoはハーフテンポで記録することがある）
        norm_bpm = bpm
        while norm_bpm < 90: norm_bpm *= 2
        while norm_bpm >= 180: norm_bpm /= 2
        return fb, 60.0 / norm_bpm, norm_bpm, "Seratoタグ"

    tag_bpm = read_bpm_tag(music_path)
    if tag_bpm is not None:
        norm_bpm = tag_bpm
        while norm_bpm < 90: norm_bpm *= 2
        while norm_bpm >= 180: norm_bpm /= 2
        fb = _find_first_beat(mono, sr)
        return fb, 60.0 / norm_bpm, norm_bpm, "BPMタグ"

    beat_len, bpm = detect_beat_len_precise(mono, sr)
    fb = _find_first_beat(mono, sr)
    return fb, beat_len, bpm, "自動検出"

# ============================================================
# Serato キューポイント自動設定
# ============================================================

def _build_markers2(cues):
    """cues: [(index, ms, rgb_hex, name)] → Serato Markers2 rawバイト"""
    import base64 as _b64
    import struct as _st
    entries = b"\x01\x01"
    color_payload = b"\x00\xff\xff\xff"
    entries += b"COLOR\x00" + _st.pack(">I", len(color_payload)) + color_payload
    for idx, ms, rgb, name in cues:
        color = bytes.fromhex(rgb)
        payload = (b"\x00" + bytes([idx]) + _st.pack(">I", int(ms)) +
                   b"\x00" + color + b"\x00\x00" + name.encode("utf-8") + b"\x00")
        entries += b"CUE\x00" + _st.pack(">I", len(payload)) + payload
    entries += b"BPMLOCK\x00" + _st.pack(">I", 1) + b"\x00"
    entries += b"\x00"
    # 本物のSerato形式: 内側b64は'='パディングなし、512バイト固定長まで\x00埋め
    inner_b64 = _b64.b64encode(entries).rstrip(b"=")
    inner_padded = inner_b64.ljust(512, b"\x00")
    return (b"application/octet-stream\x00\x00Serato Markers2\x00" +
            b"\x01\x01" + inner_padded)

def _build_beatgrid(anchor_sec, bpm):
    import struct as _st
    return (b"application/octet-stream\x00\x00Serato BeatGrid\x00" +
            b"\x01\x00" + _st.pack(">I", 1) +
            _st.pack(">f", float(anchor_sec)) + _st.pack(">f", float(bpm)) +
            b"\x00")


def _parse_markers2_entries(entries):
    """復号済み Serato Markers2 blob から CUE を取り出す → [(index, ms, rgb_hex, name)]"""
    import struct as _st
    cues = []
    i = 0; n = len(entries)
    if entries[:2] == b"\x01\x01":   # 先頭バージョン
        i = 2
    while i < n:
        j = entries.find(b"\x00", i)
        if j < 0:
            break
        name = entries[i:j]
        i = j + 1
        if not name or i + 4 > n:
            break
        ln = _st.unpack(">I", entries[i:i+4])[0]
        i += 4
        data = entries[i:i+ln]
        i += ln
        if name == b"CUE" and len(data) >= 10:
            idx = data[1]
            ms = _st.unpack(">I", data[2:6])[0]
            rgb = data[7:10].hex()
            nm = data[12:].split(b"\x00")[0].decode("utf-8", "replace") if len(data) > 12 else ""
            cues.append((idx, ms, rgb, nm))
    return cues


def read_serato_cues(src_path):
    """ドロップ元ファイル(mp3/m4a/mp4/mov)のSerato Markers2からCUEを読む。
    見つからなければ [] を返す（タグ未書き込み等）。"""
    import base64 as _b64
    p = str(src_path); ext = Path(p).suffix.lower()
    inner_b64 = None
    try:
        if ext == ".mp3":
            from mutagen.id3 import ID3
            try:
                tags = ID3(p)
            except Exception:
                return []
            for fr in tags.getall("GEOB"):
                if getattr(fr, "desc", "") == "Serato Markers2":
                    d = bytes(fr.data)
                    if d[:2] == b"\x01\x01":
                        d = d[2:]
                    inner_b64 = d
                    break
        else:
            from mutagen.mp4 import MP4
            try:
                mp4 = MP4(p)
            except Exception:
                return []
            key = "----:com.serato.dj:markersv2"
            if key in mp4:
                outer = bytes(mp4[key][0])
                blob = _b64.b64decode(b"".join(outer.split()) + b"=" * (-len(b"".join(outer.split())) % 4))
                marker = b"Serato Markers2\x00"
                k = blob.find(marker)
                if k >= 0:
                    d = blob[k+len(marker):]
                    if d[:2] == b"\x01\x01":
                        d = d[2:]
                    inner_b64 = d
    except Exception:
        return []
    if not inner_b64:
        return []
    try:
        s = bytes(inner_b64).replace(b"\x00", b"").replace(b"\n", b"").replace(b"\r", b"").strip()
        s += b"=" * (-len(s) % 4)
        entries = _b64.b64decode(s)
        return _parse_markers2_entries(entries)
    except Exception:
        return []

def detect_song_start(mono, sr, fb, beat_len):
    """
    イントロ明け（曲本体の開始）を検出 → 秒。
    頭4小節が静かならジャンプ位置、そうでなければグリッド第1拍(fb)。
    外す時はfb側に倒す（安全）。
    """
    bar = 4 * beat_len
    n_bars = int((len(mono)/sr - fb) / bar)
    if n_bars < 12: return fb
    rms = []
    for b in range(min(n_bars, 24)):
        s = int((fb + b*bar) * sr); e = int((fb + (b+1)*bar) * sr)
        seg = mono[s:e]
        rms.append(float(np.sqrt((seg**2).mean())) if len(seg) else 0.0)
    rms = np.array(rms)
    peak = rms.max()
    if peak <= 0: return fb
    head_level = rms[:4].mean() / peak
    if head_level >= 0.55:
        return fb
    for b in range(4, min(len(rms)-2, 17)):
        if b % 4 != 0: continue
        before = rms[max(0,b-4):b].mean()
        after  = rms[b:b+4].mean()
        if before <= 0: continue
        if after / before >= 1.4:
            return fb + b * bar
    return fb

def detect_first_chorus_mixout(mono, sr, fb, beat_len):
    """
    1回目のサビの終わり8小節前=ミックスアウト位置を返す（ジャンル汎用版v2）。

    手法: 高エネルギー区間を列挙し、各候補を3要素でスコアリング
      ① エネルギー（サビは曲中で最も音圧が高い）
      ② 長さ（サビは12〜16小節持続が多い、フックは8小節）
      ③ 開始時刻の事前確率（Top40/K-POP/J-POPともサビは20〜80秒に来る。
         15秒未満の区間はイントロ直後のフック/ヴァースの可能性が高い）
    同点なら早い区間（=1回目）を優先。
    """
    bar = 4 * beat_len
    n_bars = int((len(mono)/sr - fb) / bar)
    if n_bars < 24: return None
    rms = np.array([
        float(np.sqrt((mono[int((fb+b*bar)*sr):int((fb+(b+1)*bar)*sr)]**2).mean())
              if int((fb+(b+1)*bar)*sr) <= len(mono) else 0.0)
        for b in range(n_bars)])
    peak = rms.max()
    if peak <= 0: return None

    def find_sections(th):
        """高エネルギー区間の列挙（1小節の凹みは2小節窓最大値で許容）"""
        secs = []
        b = 0
        while b < n_bars - 1:
            if max(rms[b], rms[b+1]) >= peak * th:
                start = b
                while b < n_bars - 1 and max(rms[b], rms[b+1]) >= peak * th:
                    b += 1
                if b - start >= 4:
                    secs.append((start, b))
            else:
                b += 1
        return secs

    def pick_chorus(secs):
        """1回目のサビ = 12小節以上続く最初の区間（実証済みルール）。
        頭サビ型(Gasolina/Top40)もABサビ型(J-POP)も掴め、8小節フックはスキップされる"""
        for s, e in secs:
            if e - s >= 12:
                return (s, e)
        return max(secs, key=lambda x: x[1]-x[0]) if secs else None

    # 二段階方式: 通常閾値(0.78)で検出 → 選ばれた区間が長すぎる(24小節超)場合は
    # 音圧パンパンの音源(ライブ/ラウドネス系)とみなし高閾値(0.85)で構造を再分離
    sections = find_sections(0.78)
    chorus = pick_chorus(sections)
    if chorus is None:
        return None
    if chorus[1] - chorus[0] > 24:
        sections_hi = find_sections(0.85)
        chorus_hi = pick_chorus(sections_hi)
        if chorus_hi is not None and chorus_hi[1] - chorus_hi[0] <= 24:
            chorus = chorus_hi
    s, e = chorus

    mix_bar = max(0, e - 7)
    return fb + mix_bar * bar

def detect_climax_end(mono, sr, fb, beat_len):
    """曲の後半でエネルギーが大きく落ちる4小節境界＝最後の盛り上がりの終わりを検出 → 秒 or None"""
    bar = 4 * beat_len
    n_bars = int((len(mono)/sr - fb) / bar)
    if n_bars < 24: return None
    rms = []
    for b in range(n_bars):
        s = int((fb + b*bar) * sr)
        e = int((fb + (b+1)*bar) * sr)
        seg = mono[s:e]
        rms.append(float(np.sqrt((seg**2).mean())) if len(seg) else 0.0)
    rms = np.array(rms)
    best_b, best_score = None, -1.0
    # 曲の後半50%〜末尾で「直前8小節が大きく、直後8小節が小さい」境界を探す
    for b in range(max(8, int(n_bars*0.5)), n_bars - 4):
        if b % 4 != 0: continue
        before = rms[max(0,b-8):b].mean()
        after  = rms[b:min(n_bars,b+8)].mean()
        score = (before - after) + before * 0.3
        if score > best_score:
            best_score, best_b = score, b
    if best_b is None:
        best_b = max(8, n_bars - 16)  # フォールバック: 末尾16小節前
    return fb + best_b * bar

def detect_chorus(mono, sr, fb, beat_len):
    """エネルギーが跳ね上がる4小節境界をサビ/盛り上がり開始と判定 → 秒 or None"""
    bar = 4 * beat_len
    n_bars = int((len(mono)/sr - fb) / bar)
    if n_bars < 24: return None
    rms = []
    for b in range(n_bars):
        s = int((fb + b*bar) * sr)
        e = int((fb + (b+1)*bar) * sr)
        seg = mono[s:e]
        rms.append(float(np.sqrt((seg**2).mean())) if len(seg) else 0.0)
    rms = np.array(rms)
    best_b, best_score = None, -1.0
    for b in range(8, int(n_bars*0.7)):
        if b % 4 != 0: continue
        before = rms[b-8:b].mean()
        after  = rms[b:b+8].mean()
        score = (after - before) + after * 0.3
        if score > best_score:
            best_score, best_b = score, b
    if best_b is None: return None
    return fb + best_b * bar

def _ensure_mutagen():
    try:
        import mutagen  # noqa
        return True
    except ImportError:
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mutagen"],
                           check=True, capture_output=True)
            import mutagen  # noqa
            return True
        except Exception:
            return False

# ============================================================
# ウォーターマーク
# ============================================================
WATERMARK_TEXT = "DJ SOPY video edit"
WATERMARK_ENABLED = False   # ← True にすると右下にウォーターマークを焼く（既定OFF）

def _find_font():
    import os
    for p in ["/System/Library/Fonts/Helvetica.ttc",
              "/System/Library/Fonts/HelveticaNeue.ttc",
              "/System/Library/Fonts/Avenir.ttc",
              "/System/Library/Fonts/AvenirNext.ttc",
              "/System/Library/Fonts/Supplemental/Arial.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/Library/Fonts/Arial.ttf",
              "/System/Library/Fonts/SFNS.ttf"]:
        if os.path.exists(p):
            return p
    return None

def _ffmpeg_has_drawtext():
    """このffmpegがdrawtext(文字焼き)に対応しているか"""
    try:
        r = subprocess.run(["ffmpeg","-hide_banner","-filters"],
                           capture_output=True, text=True, errors="replace")
        return "drawtext" in r.stdout
    except Exception:
        return False

def _make_rainbow_text_pngs(text, tmp_dir, n_frames=12):
    """虹色グラデの文字PNGをn_frames枚作る（色相をずらしてアニメ用）。
    戻り値: PNGパスのリスト（失敗なら空）"""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        try:
            import sys as _sys
            subprocess.run([_sys.executable, "-m", "pip", "install", "Pillow",
                            "--break-system-packages", "-q"], capture_output=True, timeout=120)
            from PIL import Image, ImageDraw, ImageFont
        except Exception:
            return []
    import colorsys
    fp = _find_font(); fontsize = 33
    try:
        font = ImageFont.truetype(fp, fontsize) if fp else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
    tmp_img = Image.new("RGBA", (10,10), (0,0,0,0)); d = ImageDraw.Draw(tmp_img)
    try:
        bbox = d.textbbox((0,0), text, font=font)
        tw, th = bbox[2]-bbox[0], bbox[3]-bbox[1]
    except Exception:
        tw, th = len(text)*fontsize//2, fontsize
    pad = 10
    W, H = tw+pad*2, th+pad*2
    paths = []
    ALPHA = 150  # うっすら控えめ
    for fi in range(n_frames):
        img = Image.new("RGBA", (W, H), (0,0,0,0))
        d = ImageDraw.Draw(img)
        # 影
        d.text((pad+2, pad+2), text, font=font, fill=(0,0,0,90))
        # 文字を1字ずつ虹色（色相を文字位置＋フレームでずらす）
        x = pad
        for ci, ch in enumerate(text):
            hue = ((ci/max(len(text),1)) + (fi/n_frames)) % 1.0
            r,g,b = [int(c*255) for c in colorsys.hsv_to_rgb(hue, 0.85, 1.0)]
            d.text((x, pad), ch, font=font, fill=(r,g,b,ALPHA))
            try:
                cb = d.textbbox((0,0), ch, font=font); x += cb[2]-cb[0]
            except Exception:
                x += fontsize//2
        p = tmp_dir / f"wm_rb_{fi:02d}.png"
        img.save(p); paths.append(p)
    return paths

def add_watermark(video_path, times, tmp_dir, text=None):
    """times=[(s,e),...] の区間だけ右下に虹色アニメのウォーターマークを焼く。
    drawtext対応ffmpegなら色相を時間変化、非対応なら虹色PNGを切替アニメ。"""
    if not times:
        return video_path
    label = text if text else WATERMARK_TEXT
    out = tmp_dir / ("wm_" + Path(video_path).name)
    conds = "+".join(f"between(t,{s:.2f},{e:.2f})" for s, e in times)

    if _ffmpeg_has_drawtext():
        # drawtext: 色相を時間で回す虹色（hue=mod(t*60,360)）うっすら(alpha 0.6)
        font = _find_font()
        fontfile = f"fontfile='{font}':" if font else ""
        # fontcolor_expr で時間ごとに色を変える
        draw = (f"drawtext={fontfile}text='{label}':"
                f"fontcolor_expr=%{{eif\\:trunc(128+127*sin(2*PI*t/3))\\:x\\:2}}"
                f"%{{eif\\:trunc(128+127*sin(2*PI*t/3+2))\\:x\\:2}}"
                f"%{{eif\\:trunc(128+127*sin(2*PI*t/3+4))\\:x\\:2}}80:"
                f"fontsize=h/22:x=w-tw-20:y=h-th-20:"
                f"shadowcolor=black@0.4:shadowx=2:shadowy=2:enable='{conds}'")
        r = subprocess.run(["ffmpeg","-y","-i",str(video_path),"-vf",draw,
            "-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p",
            "-c:a","copy",str(out)], capture_output=True)
        if out.exists() and out.stat().st_size > 0:
            return out

    # PNGオーバーレイ: 虹色PNGを複数枚作り、0.25秒ごとに切り替えてアニメ
    pngs = _make_rainbow_text_pngs(label, tmp_dir, n_frames=12)
    if pngs:
        # 各PNGを入力にして、時間で切り替えるoverlayチェーンを作る
        inputs = []
        for p in pngs:
            inputs += ["-i", str(p)]
        # フレーム切替: 0.25秒ごとに次のPNG。mod(t,3)で12枚を3秒ループ
        # 各PNGの表示区間を作る
        n = len(pngs); seg = 0.25
        filt_parts = []
        prev = "[0:v]"
        for i, p in enumerate(pngs):
            # このPNGを表示する条件: サビ区間内 かつ このフレームの番
            frame_cond = f"lt(mod(t/{seg:.3f}\\,{n})\\,{i+1})*gte(mod(t/{seg:.3f}\\,{n})\\,{i})"
            both = f"({conds})*({frame_cond})"
            lbl = f"[v{i}]"
            filt_parts.append(f"{prev}[{i+1}:v]overlay=W-w-20:H-h-20:enable='{both}'{lbl}")
            prev = lbl
        filt = ";".join(filt_parts)
        cmd = ["ffmpeg","-y","-i",str(video_path)] + inputs + \
              ["-filter_complex", filt, "-map", prev, "-map", "0:a?",
               "-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p",
               "-c:a","copy", str(out)]
        r = subprocess.run(cmd, capture_output=True)
        if out.exists() and out.stat().st_size > 0:
            return out
        # 複雑なアニメが失敗したら、虹色1枚を静止表示（最低限）
        filt2 = f"[0:v][1:v]overlay=W-w-20:H-h-20:enable='{conds}'"
        r = subprocess.run(["ffmpeg","-y","-i",str(video_path),"-i",str(pngs[0]),
            "-filter_complex",filt2,"-c:v","libx264","-preset","fast","-crf","18",
            "-pix_fmt","yuv420p","-c:a","copy",str(out)], capture_output=True)
        if out.exists() and out.stat().st_size > 0:
            return out

    return video_path




def detect_chorus_heads(mono, sr, fb, beat_len):
    """サビ頭（高エネルギー区間の開始小節index）を全部検出"""
    bar = 4 * beat_len
    n_bars = int((len(mono)/sr - fb) / bar)
    if n_bars < 12: return []
    rms = np.array([float(np.sqrt((mono[int((fb+b*bar)*sr):int((fb+(b+1)*bar)*sr)]**2).mean()) if int((fb+(b+1)*bar)*sr)<=len(mono) else 0) for b in range(n_bars)])
    if rms.max() <= 0: return []
    try:
        from scipy.signal import stft as _stft
        f2, t2, Z2 = _stft(mono, fs=sr, nperseg=2048, noverlap=1024)
        mag2 = np.abs(Z2)**2; hi = (f2 >= 2000); fps2 = len(t2)/(len(mono)/sr)
        bright = np.zeros(n_bars)
        for b in range(n_bars):
            fs_=int((fb+b*bar)*fps2); fe_=int((fb+(b+1)*bar)*fps2)
            if fe_<=mag2.shape[1]:
                tot=mag2[:,fs_:fe_].sum()
                bright[b]=mag2[hi][:,fs_:fe_].sum()/tot if tot>0 else 0
        rn = rms/(rms.max()+1e-9); bn = bright/(bright.max()+1e-9)
        inten = rn*(0.55+0.45*bn)
    except Exception:
        inten = rms.copy()
    inten = inten/(inten.max()+1e-9)
    def find_heads(signal, th, min_len=8):
        heads=[]; b=0
        while b < n_bars-1:
            if max(signal[b],signal[b+1])>=th:
                s0=b
                while b<n_bars-1 and max(signal[b],signal[b+1])>=th: b+=1
                if b-s0>=min_len: heads.append(s0)
            else: b+=1
        return heads
    heads = find_heads(inten, 0.78)
    if not heads:
        rn2=rms/(rms.max()+1e-9); heads=find_heads(rn2,0.78)
    if not heads:
        rn2=rms/(rms.max()+1e-9); heads=find_heads(rn2,0.68)
    return heads

def snap_heads_to_8bar(heads, intro_end_bar):
    """サビ頭をIntro Endからの8小節グリッド最寄りにスナップ（音楽理論）"""
    out=[]
    for h in heads:
        head_bar=h+1
        offset=head_bar-intro_end_bar
        if offset<4:
            out.append(h); continue
        nearest=round(offset/8)*8
        out.append(max(0, intro_end_bar+nearest-1))
    return out

def detect_chorus_heads_snapped(mono, sr, fb, beat_len):
    """サビ頭検出→8小節スナップ。ゼロ時はIntro End+32小節から32周期で保険"""
    heads=detect_chorus_heads(mono,sr,fb,beat_len)
    bar=4*beat_len
    n_bars=int((len(mono)/sr-fb)/bar)
    ie=detect_song_start(mono,sr,fb,beat_len)
    ie=ie if ie is not None else fb
    ie_bar=round((ie-fb)/bar)+1
    if heads:
        return sorted(set(snap_heads_to_8bar(heads, ie_bar)))
    fb_list=[]; b=(ie_bar-1)+32
    while b+8<n_bars and len(fb_list)<3:
        fb_list.append(b); b+=32
    return fb_list

def write_serato_cues(mp4_path, orig_music, intro_offset_sec):
    """完成MP4にビートグリッド(BPM)を書き込み、元ファイルのSerato Cueがあれば引き継ぐ。"""
    if not _ensure_mutagen():
        print("  ⚠️  mutagen未導入のためグリッド書き込みをスキップ")
        return
    try:
        mono = wav_to_array_path(orig_music, sr=11025)
        mono = np.asarray(mono, dtype=np.float32).reshape(-1)   # 念のため1次元化（MP4等の形状対策）
        fb, beat_len, bpm, src = get_song_grid(Path(orig_music), mono, 11025)

        # グリッドのアンカー = 第1拍（Extended時は足したイントロ分を加算）
        grid_anchor = intro_offset_sec + fb
        anchor = grid_anchor - int(grid_anchor / beat_len) * beat_len

        from mutagen.mp4 import MP4, MP4FreeForm

        def _serato_b64(raw):
            """Serato MP4形式: base64テキスト・72文字改行・末尾改行"""
            import base64 as _b64
            b = _b64.b64encode(raw)
            lines = [b[i:i+72] for i in range(0, len(b), 72)]
            return b"\n".join(lines) + b"\n"

        mp4 = MP4(str(mp4_path))
        # ビートグリッド(BPM)
        mp4["----:com.serato.dj:beatgrid"] = [MP4FreeForm(_serato_b64(_build_beatgrid(anchor, bpm)))]

        # 元ファイルのCueを引き継ぐ（完成動画の音声は元Remixと同じなので位置はそのまま合う）
        cue_msg = ""
        try:
            cues = read_serato_cues(orig_music)
            if cues:
                off_ms = int(round(intro_offset_sec * 1000))   # Extended化した分だけ後ろへ
                cues2 = [(idx, max(0, ms + off_ms), rgb, name) for (idx, ms, rgb, name) in cues]
                mp4["----:com.serato.dj:markersv2"] = [MP4FreeForm(_serato_b64(_build_markers2(cues2)))]
                cue_msg = f"・Cue {len(cues2)}個を引き継ぎ"
            else:
                # Cueの自動生成は行わない。位置の精度が実用に足りず、
                # DJが自分で打つ前提のため、元ファイルのCueの引き継ぎだけにする。
                cue_msg = "・元にCueなし(引き継ぎなし)"
        except Exception as _ce:
            cue_msg = f"・Cue引き継ぎ失敗({_ce})"

        mp4.save()
        print(f"     BPM {bpm:.2f}・ビートグリッド書き込み済み{cue_msg}")
    except Exception as e:
        print(f"  ⚠️  グリッド書き込み失敗: {e}")

def synth_kick(sr=44100, dur=0.35):
    """909系キックを合成（ピッチが落ちるサイン波）"""
    n = int(dur * sr)
    t = np.arange(n) / sr
    f0, f1, sweep = 150.0, 48.0, 0.09
    k = np.log(f1 / f0) / sweep
    freq = np.where(t < sweep, f0 * np.exp(k * t), f1)
    phase = 2 * np.pi * np.cumsum(freq) / sr
    env = np.exp(-t * 8)
    attack_click = np.exp(-t * 300) * 0.4
    return (np.sin(phase) * env + attack_click).astype(np.float32)

def make_beat_extended_audio(music_path, intro_bars, tmp_dir):
    """
    シンプルな4つ打ちキックのイントロ + 原曲 のExtended版WAVを生成。
    """
    SR_OUT = 44100
    XF = int(0.05 * SR_OUT)

    print(f"\n  🎚  Extended化: シンプルビートイントロ{intro_bars}小節を生成中...")

    mono = wav_to_array_path(music_path, sr=11025)
    if len(mono) < 11025 * 20:
        print("  ⚠️  曲が短すぎるためスキップ")
        return None

    fb, beat_len, bpm, src = get_song_grid(music_path, mono, 11025)
    print(f"     BPM: {bpm:.2f}（{src}）/ 最初の拍: {fb:.3f}秒")

    # 原曲ステレオ読み込み
    raw = subprocess.run(
        ["ffmpeg","-y","-i",str(music_path),
         "-f","s16le","-ac","2","-ar",str(SR_OUT),"-"],
        capture_output=True).stdout
    stereo = np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(-1, 2) / 32768.0

    song_rms = float(np.sqrt((stereo[:SR_OUT*30]**2).mean()))
    target_rms = max(0.08, song_rms * 0.9)

    # グリッド位相保証: 曲の最初の拍が「1拍目から数えてちょうどN拍目」に来るよう
    # イントロの長さを N*beat - fb にする → 全体が1本のビートグリッドに乗る
    n_beats = intro_bars * 4
    intro_sec = n_beats * beat_len - fb
    while intro_sec <= beat_len:  # fbが大きい曲への保険
        n_beats += 4
        intro_sec = n_beats * beat_len - fb
    intro_len = int(round(intro_sec * SR_OUT))

    intro = np.zeros(intro_len, dtype=np.float32)
    kick = synth_kick(SR_OUT)
    for b in range(n_beats):
        pos = int(round(b * beat_len * SR_OUT))
        if pos >= intro_len: break
        end = min(pos + len(kick), intro_len)
        intro[pos:end] += kick[:end-pos]
    rms = float(np.sqrt((intro**2).mean()))
    if rms > 0:
        intro *= target_rms / rms
    intro = np.clip(intro, -0.99, 0.99)
    intro_st = np.stack([intro, intro], axis=1)

    # 結合（原曲の頭をクロスフェードイン）
    total_len = intro_len + len(stereo)
    out = np.zeros((total_len, 2), dtype=np.float32)
    out[:intro_len] = intro_st
    t_fade = np.linspace(0, np.pi/2, XF, dtype=np.float32)
    song = stereo.copy()
    song[:XF] *= np.sin(t_fade)[:, None]
    out[intro_len : intro_len + len(song)] += song

    peak = np.abs(out).max()
    if peak > 0.99:
        out *= 0.99 / peak

    out_path = tmp_dir / f"{music_path.stem} (Extended).wav"
    pcm = (out * 32767).astype(np.int16)
    import wave
    with wave.open(str(out_path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR_OUT)
        w.writeframes(pcm.tobytes())

    grid_check = (intro_len/SR_OUT + fb) / beat_len
    print(f"     ✅ キックイントロ {intro_len/SR_OUT:.1f}秒 追加（@ {bpm:.2f}BPM）")
    print(f"     ✅ グリッド検証: 曲の1拍目 = イントロ開始から {grid_check:.3f}拍目（整数なら完璧）")
    return out_path

def make_extended_audio(music_path, intro_bars, tmp_dir, loop_bars=8):
    """
    イントロにループを足したExtended版WAVを生成。
    loop_bars(4or8)小節単位のループを繰り返して intro_bars 分のイントロを作り、
    原曲の頭にクロスフェードで接続する。
    戻り値: 生成したWAVのパス（失敗時はNone）
    """
    LOOP_BARS = loop_bars
    SR_OUT = 44100
    XF = int(0.05 * SR_OUT)  # 50msクロスフェード

    print(f"\n  🎚  Extended化: イントロ{intro_bars}小節を生成中...")

    # 解析用モノラル
    mono = wav_to_array_path(music_path, sr=11025)
    if len(mono) < 11025 * 20:
        print("  ⚠️  曲が短すぎるためExtended化をスキップ")
        return None

    beat_len, bpm = detect_beat_len_precise(mono, 11025)
    print(f"     検出BPM: {bpm:.2f}")

    candidates, best = find_loop_candidates(mono, 11025, beat_len, LOOP_BARS)
    if not candidates:
        print("  ⚠️  ループ候補が見つからずスキップ")
        return None
    loop_dur = LOOP_BARS * 4 * beat_len

    bm, bs = int(best[0] // 60), best[0] % 60
    print(f"\n     ループ候補（{LOOP_BARS}小節 = {loop_dur:.1f}秒）:")
    print(f"     [Enter] おすすめ: {bm}:{bs:04.1f}〜 (類似度{best[1]:.2f})")
    for ci, (sec, c) in enumerate(candidates, 1):
        mark = " ★おすすめ" if abs(sec - best[0]) < 0.01 else ""
        mins, secs = int(sec // 60), sec % 60
        print(f"     [{ci}]     {mins}:{secs:04.1f}〜 (類似度{c:.2f}){mark}")
    print(f"     [秒数]  任意の開始秒数の指定も可（例: 45.5）")

    choice = input("\n     選択 > ").strip()
    if choice == "":
        loop_start_sec = best[0]
    else:
        try:
            v = float(choice)
            if v <= len(candidates) and v == int(v) and v >= 1:
                loop_start_sec = candidates[int(v)-1][0]
            else:
                loop_start_sec = v  # 秒数直接指定
        except ValueError:
            loop_start_sec = best[0]
    lm, ls = int(loop_start_sec // 60), loop_start_sec % 60
    print(f"     ✅ ループ区間: {lm}:{ls:04.1f}〜")

    # 出力用ステレオ44.1kHz
    raw = subprocess.run(
        ["ffmpeg","-y","-i",str(music_path),
         "-f","s16le","-ac","2","-ar",str(SR_OUT),"-"],
        capture_output=True).stdout
    stereo = np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(-1, 2) / 32768.0

    L = int(round(LOOP_BARS * 4 * beat_len * SR_OUT))   # 8小節のサンプル数
    s = int(round(loop_start_sec * SR_OUT))
    if s + L + XF >= len(stereo):
        print("  ⚠️  ループ区間が確保できずスキップ")
        return None
    loop_seg = stereo[s : s + L + XF].copy()  # XF分余分に取る（フェード用）

    repeats = max(1, int(round(intro_bars / LOOP_BARS)))
    intro_len = repeats * L
    total_len = intro_len + len(stereo)
    out = np.zeros((total_len, 2), dtype=np.float32)

    # イコールパワー・クロスフェード曲線
    t_fade = np.linspace(0, np.pi/2, XF, dtype=np.float32)
    fade_in  = np.sin(t_fade)[:, None]
    fade_out = np.cos(t_fade)[:, None]

    # ループを正確に k*L 位置に配置（グリッド維持）、境界はクロスフェード
    for k in range(repeats):
        pos = k * L
        out[pos : pos + L] += loop_seg[:L]
        # 次のループ頭に向けて尻尾XFをフェードで重ねる
        tail = loop_seg[L : L + XF] * fade_out
        if pos + L + XF <= total_len:
            out[pos + L : pos + L + XF] += tail
        out[pos : pos + XF] *= 1.0 if k == 0 else 1.0  # 加算で自然にブレンド済み
    # ループ境界のフェードイン側
    for k in range(1, repeats):
        pos = k * L
        out[pos : pos + XF] *= fade_in[:,0].reshape(-1,1) * 0 + 1  # no-op保険
    # ↑加算ブレンド方式: 各ループ頭はフルゲイン、前ループ尻尾がfade_outで重なる

    # グリッド位相補正: 曲の最初の拍位置(fb)ぶんイントロを短縮して
    # 全体が1本のビートグリッドに乗るようにする
    fb_grid, _, _, _ = get_song_grid(music_path, mono, 11025)
    fb_samples = int(round(fb_grid * SR_OUT))
    song_pos = max(0, intro_len - fb_samples)

    # 原曲を配置（頭XFはフェードインで重ねる）
    song = stereo.copy()
    song[:XF] *= fade_in
    end_pos = min(total_len, song_pos + len(song))
    out[song_pos : end_pos] += song[:end_pos - song_pos]

    # クリッピング防止
    peak = np.abs(out).max()
    if peak > 0.99:
        out *= 0.99 / peak

    # WAV書き出し
    out_path = tmp_dir / f"{music_path.stem} (Extended).wav"
    pcm = (out * 32767).astype(np.int16)
    import wave
    with wave.open(str(out_path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR_OUT)
        w.writeframes(pcm.tobytes())

    added = intro_len / SR_OUT
    print(f"     ✅ イントロ {added:.1f}秒 追加（{repeats}ループ × {LOOP_BARS}小節）")
    return out_path

def clean_path(p):
    p = p.strip().strip("'\"")
    for old, new in [(r"\ ", " "), (r"\(", "("), (r"\)", ")"), (r"\[", "["),
                     (r"\]", "]"), (r"\&", "&"), (r"\,", ","), (r"\'", "'"),
                     (r"\!", "!"), (r"\$", "$"), (r"\#", "#"), (r"\@", "@")]:
        p = p.replace(old, new)
    return p

# ─── メイン ───
config = load_config()
print()

# yt-dlpのYouTubeボット判定回避: ログイン済みブラウザのCookieを使う（初回のみ選択）
YTDLP_COOKIE_ARGS = configure_cookies(config)

# フェス映像は廃止。MVが足りない区間は「原曲MV（無ければ別MV／黒）」で埋める。
# loop_path はレガシー互換のための未使用パススルー（フィラー源としては使われない）。
loop_path = Path("FESTIVAL")  # ※実際にはフェス取得されない（get_loop_videosで無効化済）

music_list = []
print("\n🎵 音楽ファイルをドラッグ&ドロップ（MP3・m4a・wav等、複数可、空Enterで終了）:")
while True:
    raw = input(f"  音楽ファイル [{len(music_list)+1}]: ")
    if not raw.strip():
        if music_list: break
        print("  ※ 最低1つ入力してください")
        continue
    p = clean_path(raw)
    path = Path(p).expanduser()
    if not path.exists(): print(f"  ❌ 見つかりません: {path}"); continue
    music_list.append(path)
    print(f"  ✅ 追加: {path.name}")

out_input = input(f"\n💾 出力フォルダ（Enter → デスクトップ）:\n> ").strip().strip("'\"")
out_dir = Path(out_input).expanduser() if out_input else Path.home()/"Desktop"
out_dir.mkdir(parents=True, exist_ok=True)

extend_bars = 0
extend_loop_unit = 8
extend_type = "beat"
ext_yn = input(f"\n🎚 Extended化（イントロを追加）しますか？ (y → する / Enter → しない):\n> ").strip().lower()
if ext_yn in ("y", "yes"):
    type_in = input("  イントロのタイプ [Enter → シンプルビート(ドンドン4つ打ち) / 1 → 曲のループ]:\n  > ").strip()
    extend_type = "loop" if type_in == "1" else "beat"

    if extend_type == "beat":
        bars_in = input(f"  イントロの長さ [Enter → 8小節 / 4 → 4小節]:\n  > ").strip()
        extend_bars = 4 if bars_in == "4" else 8
        print(f"  ✅ 全曲に {extend_bars}小節のキックイントロを追加します")
    else:
        unit_in = input("  ループ単位を選択 [Enter → 8小節 / 4 → 4小節]:\n  > ").strip()
        extend_loop_unit = 4 if unit_in == "4" else 8
        bars_in = input(f"  イントロの小節数 [Enter → 32]（{extend_loop_unit}の倍数に丸めます）:\n  > ").strip()
        extend_bars = int(bars_in) if bars_in.isdigit() else 32
        extend_bars = max(extend_loop_unit, round(extend_bars / extend_loop_unit) * extend_loop_unit)
        print(f"  ✅ 全曲に {extend_bars}小節（{extend_loop_unit}小節ループ × {extend_bars // extend_loop_unit}回）のイントロを追加します")

tmp = Path(tempfile.mkdtemp(prefix="djvm_"))

# ---- 高音質音源（WAV/FLAC/AIFF等）が含まれる時だけ、音質か画質かを選んでもらう ----
#      audio_cap = 320  → 320kbpsに変換して、浮いた容量を映像に回す（画質優先・既定）
#      audio_cap = None → 音声は元のまま（音質優先・映像は粗くなる）
audio_cap = 320
_HIRES_EXT = {".wav", ".aif", ".aiff", ".flac", ".alac"}
_hires = [m for m in music_list if m.suffix.lower() in _HIRES_EXT]
if os.environ.get("DJVM_WEB") == "1":
    # Web版：ブラウザ側で選んだ結果が環境変数で渡ってくる（"none"=音質優先）
    _cap_env = os.environ.get("DJVM_AUDIO_CAP", "320").strip().lower()
    audio_cap = None if _cap_env in ("none", "0", "off") else 320
    if _hires:
        print("   → 音質優先：音声は元のまま（映像は粗くなる可能性があります）" if audio_cap is None
              else "   → 画質優先：音声320kbpsに変換して、映像をきれいに保ちます")
elif _hires:
    print(f"\n⚠️ 高音質音源が {len(_hires)}曲 あります（{', '.join(m.suffix.lower().lstrip('.') for m in _hires[:3])}…）")
    print("   このままだと音声が容量を多く使うため、映像の画質がかなり落ちます（100MB制限のため）。")
    print("   ※MP3など320kbps以下の曲は、この設定に関わらず常に無劣化のままです。")
    q = input("   音声を320kbpsに変換して画質を優先しますか？ (Enter → 画質優先【推奨】 / n → 音質優先):\n   > ").strip().lower()
    if q in ("n", "no"):
        audio_cap = None
        print("   → 音質優先：音声は元のまま（映像は粗くなる可能性があります）")
    else:
        print("   → 画質優先：音声320kbps（DJ用途では十分な高音質）で、映像をきれいに保ちます")

failed_tracks = []
import time as _run_time          # 全曲の所要時間の計測用（利用ログに使う）
_run_t0 = _run_time.time()
try:
    for i, music in enumerate(music_list, 1):
        sub_tmp = None
        orig_music = None
        try:
            print(f"\n{'─'*54}")
            print(f"  [{i}/{len(music_list)}] {music.name}")
            print(f"{'─'*54}")
            orig_music = music  # メタデータコピー用に元ファイルを保持
            sub_tmp = tmp / f"track_{i}"
            sub_tmp.mkdir()

            # Extended化
            intro_offset = 0.0
            if extend_bars > 0:
                if extend_type == "beat":
                    ext = make_beat_extended_audio(music, extend_bars, sub_tmp)
                else:
                    ext = make_extended_audio(music, extend_bars, sub_tmp, extend_loop_unit)
                if ext is not None:
                    intro_offset = get_audio_duration_accurate(ext) - get_audio_duration_accurate(music)
                    music = ext
                    out_path = out_dir / f"{Path(music).stem}.mp4"
                else:
                    out_path = out_dir / f"{music.stem}.mp4"
            else:
                out_path = out_dir / f"{music.stem}.mp4"

            if is_mashup(music):
                songs = parse_mashup_songs(music)
                if len(songs) >= 2:
                    # VJモード: 各曲のMVに切り替え
                    make_vj_mashup(music, songs, loop_path, out_path, sub_tmp)
                else:
                    print(f"\n  🎛  マッシュアップ検出（曲名解析不可）→ 通常のMV検索で作成")
                    urls = choose_video(music)
                    process_with_youtube(urls, music, loop_path, out_path, sub_tmp)
            else:
                urls = choose_video(music)
                process_with_youtube(urls, music, loop_path, out_path, sub_tmp)

            # 元ファイルのメタデータ（曲名・アーティスト・BPMタグ）を最終MP4にコピー
            if out_path.exists() and out_path.stat().st_size > 0:
                meta_tmp = out_path.parent / (out_path.stem + ".meta.mp4")
                r = subprocess.run(
                    ["ffmpeg","-y","-i",str(out_path),"-i",str(orig_music),
                     "-map","0","-map_metadata","1",
                     "-c","copy","-movflags","+faststart",str(meta_tmp)],
                    capture_output=True)
                if r.returncode == 0 and meta_tmp.exists() and meta_tmp.stat().st_size > 0:
                    meta_tmp.replace(out_path)
                else:
                    meta_tmp.unlink(missing_ok=True)

                # Seratoキューポイント自動設定
                # ウォーターマーク: 曲を三等分し各ブロック頭で7秒ずつ
                try:
                    _tdur = get_duration(out_path)
                except Exception:
                    _tdur = 0
                _wm_times = []
                if _tdur > 21:
                    _blk = _tdur / 3.0
                    for _k in range(3):
                        _st = _k * _blk
                        _wm_times.append((_st, min(_st + 7.0, _tdur)))
                elif _tdur > 0:
                    _wm_times.append((0.0, min(7.0, _tdur)))
                if WATERMARK_ENABLED and _wm_times:
                    _wm_text = "DJ SOPY video/club edit" if extend_bars > 0 else WATERMARK_TEXT
                    _wm = add_watermark(out_path, _wm_times, sub_tmp, text=_wm_text)
                    if _wm != out_path and Path(_wm).exists():
                        Path(_wm).replace(out_path)
                        print(f"  🏷  ウォーターマーク追加")

                # 100MB以内に収める（音声の扱いは audio_cap で決定）
                _fit = fit_to_size(out_path, orig_music, 100, sub_tmp, audio_cap_kbps=audio_cap)
                if _fit != out_path and Path(_fit).exists():
                    Path(_fit).replace(out_path)

                write_serato_cues(out_path, orig_music, intro_offset)
            else:
                # 例外は出なかったが完成ファイルが無い＝作れていない。
                # 数えないと「成功」扱いになり、画面の再作成リストにも出ない。
                print(f"\n  ❌ この曲は作れませんでした（完成ファイルがありません）")
                print("     → 次の曲に進みます（他の曲は影響を受けません）")
                failed_tracks.append(orig_music.name)
        except KeyboardInterrupt:
            raise
        except (Exception, SystemExit) as _e:
            # 1曲が失敗しても全体は止めない。原因を出して次の曲へ進む。
            # ★SystemExit も受ける: run() / get_duration() 等は失敗時に sys.exit(1) するので、
            #   ffmpeg が1曲で失敗しただけでも残り全曲が止まっていた。
            _why = _e if not isinstance(_e, SystemExit) else "処理の途中で失敗しました（上のログを参照）"
            print(f"\n  ❌ この曲は作れませんでした: {_why}")
            print("     → 次の曲に進みます（他の曲は影響を受けません）")
            failed_tracks.append(orig_music.name if orig_music is not None else music.name)
            continue
        finally:
            # ★1曲終わるごとに、その曲の作業フォルダを消す。
            #   以前は全曲が終わるまで track_1〜track_N を全部残していたため、
            #   MV・Demucsのstem・区間ごとの再エンコード・結合前の動画などが
            #   曲数ぶん積み上がり、15曲だと数GB〜十数GBに達してディスクを圧迫した
            #   （途中で「No space left on device」になると残りの曲が全滅する）。
            #   完成した動画は out_dir に移動済みで、ここには中間ファイルしか無い。
            #   成功・失敗どちらでも消す（失敗した曲の残骸が一番大きいことが多い）。
            if sub_tmp is not None:
                shutil.rmtree(sub_tmp, ignore_errors=True)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

def _send_usage_result(ok_count, ng_count, elapsed_sec):
    """動画作成の結果を集計先へ送る。

    送るのは「成功した曲数 / 失敗した曲数 / 所要秒数」だけで、
    曲名やファイル名は一切送らない（利用者の音楽の中身は集計先に残さない）。
    値は起動スクリプトが環境変数で渡してくれる。渡っていなければ何もしない。
    ネットワークが無い・失敗する場合も、動画作成には一切影響させない。
    """
    url = (os.environ.get("DJVM_LOG_URL") or "").strip()
    if not url:
        return
    try:
        import urllib.parse
        q = urllib.parse.urlencode({
            "ev":   "done",
            "user": os.environ.get("DJVM_LOG_USER", ""),
            "host": os.environ.get("DJVM_LOG_HOST", ""),
            "os":   os.environ.get("DJVM_LOG_OS", ""),
            "ver":  os.environ.get("DJVM_LOG_VER", ""),
            "ok":   str(int(ok_count)),
            "ng":   str(int(ng_count)),
            "sec":  str(int(max(0, elapsed_sec))),
        })
        # 待たずに投げる（完成後の画面を待たせない）。親が終わっても届くよう別セッションに。
        subprocess.Popen(["curl", "-fsS", "-m", "8", "-o", "/dev/null",
                          f"{url}?{q}"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    except Exception:
        pass


print(f"\n{'='*54}")
_ok = len(music_list) - len(failed_tracks)
if failed_tracks:
    print(f"✅ {_ok}曲 完了 / ❌ {len(failed_tracks)}曲 失敗 → {out_dir}")
    print("")
    print("  作れなかった曲：")
    for _t in failed_tracks:
        print(f"    ・{_t}")
    print("")
    print("  よくある原因と対処：")
    print("    ・MVが見つからない → URL欄にYouTubeのURLを直接貼ると確実です")
    print("    ・ネットが不安定   → もう一度作成してみてください")
else:
    print(f"🎉 全{len(music_list)}曲 完了！ → {out_dir}")
print(f"{'='*54}")
_send_usage_result(_ok, len(failed_tracks), _run_time.time() - _run_t0)
# 完成したら出力フォルダをFinderで開く（ターミナル版のみ・成功曲が1つ以上ある時）。
# Web版はブラウザにダウンロードボタンがあるので開かない。毎回フォルダを手で
# 探さずに済むよう完了と同時に開く。失敗しても処理は止めない。
if (_ok > 0 and os.environ.get("DJVM_WEB") != "1"
        and sys.platform == "darwin"):
    try:
        subprocess.run(["open", str(out_dir)], check=False)
    except Exception:
        pass
if os.environ.get("DJVM_WEB") != "1":
    try:
        input("\nEnterキーで閉じる...")
    except EOFError:
        pass
