#!/bin/bash
# ============================================================
#  🔧 DJ Video Maker — 共通セットアップ部品 (setup_common.sh)
#  各 .command から source されて使われます（単体では実行しません）。
#  役割：
#   ① 事前診断（ネット/VPN・Command Line Tools・Homebrew残骸）
#   ② Homebrewインストール（パスワード先行認証つき・対話式）
#   ③ brewが使えない時の保険：ffmpeg / ffprobe / yt-dlp を
#      静的バイナリで直接ダウンロード（パスワード不要・管理者不要）
#   ④ Python環境（venv）とライブラリ
#   ⑤ 最終検証（入っていないのに「準備完了」と言わない）
# ============================================================

# ---- 置き場所 ----
DJVM_HOME="$HOME/.dj_video_maker"
DJVM_BIN="$DJVM_HOME/bin"          # 静的バイナリの置き場（保険ルート）
mkdir -p "$DJVM_HOME" 2>/dev/null

# ---- PATH（Homebrew: Apple Silicon / Intel 両対応 ＋ 静的バイナリ置き場）----
[ -x /opt/homebrew/bin/brew ] && eval "$(/opt/homebrew/bin/brew shellenv)"
[ -x /usr/local/bin/brew ]    && eval "$(/usr/local/bin/brew shellenv)"
export PATH="$PATH:$DJVM_BIN"      # brewがあればbrew優先、無ければ静的が効く
export HOMEBREW_NO_ENV_HINTS=1 HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_ANALYTICS=1

# ---- 静的バイナリの取得元（2026-07-10 検証済み）----
#  yt-dlp : 公式リリースの固定URL（arm64+Intel両対応のUniversalバイナリ）
#  ffmpeg : martin-riedl.de のスクリプト用固定URL（署名済み・arm64/Intel別）
DJVM_YTDLP_URL="https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_macos"
case "$(uname -m)" in
  arm64) DJVM_FFARCH="arm64" ;;
  *)     DJVM_FFARCH="amd64" ;;
esac
DJVM_FFMPEG_URL="https://ffmpeg.martin-riedl.de/redirect/latest/macos/${DJVM_FFARCH}/release/ffmpeg.zip"
DJVM_FFPROBE_URL="https://ffmpeg.martin-riedl.de/redirect/latest/macos/${DJVM_FFARCH}/release/ffprobe.zip"

djvm_pause_exit(){ echo ""; read -p "Enterで閉じる..."; exit 1; }

# ============================================================
# ⓪ 軽い残骸掃除（毎回の起動時に実行して安全なものだけ）
#    ※重い掃除（venv作り直し・brew reinstall・静的バイナリ入れ直し）は
#      修復_初回からやり直し.command だけが行う
# ============================================================
djvm_light_cleanup(){
    # openssl@1.1 の壊れたリンク（"is not a valid keg" エラーの原因）
    rm -f /usr/local/opt/openssl@1.1 /opt/homebrew/opt/openssl@1.1 2>/dev/null
    # Pythonキャッシュの死骸（.pyを差し替えても古い挙動が出るのを防ぐ）
    find "$(pwd)" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null
    find "$(pwd)" -name "*.pyc" -delete 2>/dev/null
    # brewのゴミ掃除（brewがある時だけ・静かに）
    command -v brew &>/dev/null && brew cleanup 2>/dev/null
    return 0
}

# ============================================================
# ① 事前診断
# ============================================================

# --- ①-1 ネット接続（Wi-Fi / VPN / 施設のブロック検知）---
djvm_check_network(){
    echo "🌐 [診断] ネット接続を確認しています..."
    local ok=""
    for url in "https://github.com" "https://raw.githubusercontent.com"; do
        if curl -m 12 -s -o /dev/null -I "$url" 2>/dev/null; then ok="1"; break; fi
    done
    # 1回目失敗ならすこし待って再試行（瞬断対策）
    if [ -z "$ok" ]; then
        sleep 3
        curl -m 12 -s -o /dev/null -I "https://github.com" 2>/dev/null && ok="1"
    fi
    if [ -z "$ok" ]; then
        echo ""
        echo "❌ ダウンロードに必要なサイト（GitHub）につながりません。"
        echo "   よくある原因と対処："
        echo "   ・Wi-Fiが切れている／不安定 → Wi-Fiを一度切って入れ直す"
        echo "   ・VPNアプリを使っている   → VPNをオフにして、もう一度実行"
        echo "   ・お店/会社/学校のWi-Fi   → ダウンロードがブロックされている"
        echo "     ことがあります → iPhoneのテザリング等、別の回線で試す"
        echo ""
        echo "   回線を直したら、もう一度このアイコンをダブルクリックしてください。"
        djvm_pause_exit
    fi
    echo "   ✓ ネット接続OK"
}

# --- ①-2 Command Line Tools（無い／壊れている検知）---
djvm_check_clt(){
    # brewが既に動いているなら CLT も生きている（この確認はスキップ）
    command -v brew &>/dev/null && return 0
    local p
    p="$(xcode-select -p 2>/dev/null)"
    if [ -n "$p" ] && [ -d "$p" ]; then
        return 0    # 正常
    fi
    if [ -n "$p" ] && [ ! -d "$p" ]; then
        echo ""
        echo "⚠️ [診断] macOSの開発ツール(Command Line Tools)が壊れています。"
        echo "   （登録されている場所 $p が実在しません）"
        echo "   ターミナルで次の2行を順に実行して直してください："
        echo "       sudo rm -rf $p"
        echo "       xcode-select --install"
        echo "   →「インストール」ボタンのダイアログが出るので進めて、"
        echo "     終わったらもう一度このアイコンをダブルクリックしてください。"
        djvm_pause_exit
    fi
    # 未インストール → インストールダイアログをこちらから出してあげる
    echo ""
    echo "📦 [診断] macOSの開発ツール(Command Line Tools)が未インストールです。"
    echo "   今からインストール画面（ダイアログ）を出します。"
    echo "   →「インストール」を押して完了までお待ちください（10〜20分）。"
    echo "   → 完了したら、もう一度このアイコンをダブルクリックしてください。"
    xcode-select --install 2>/dev/null
    djvm_pause_exit
}

# --- ①-3 Homebrewの残骸（コマンドは無いのにフォルダだけ残っている）---
djvm_check_brew_leftover(){
    command -v brew &>/dev/null && return 0
    if [ -d /opt/homebrew/Cellar ] || [ -d /usr/local/Homebrew ]; then
        echo ""
        echo "⚠️ [診断] 以前のHomebrewの残骸が見つかりました（コマンドは使えない状態）。"
        echo "   このまま上書きインストールを試みます。それで直ることが多いですが、"
        echo "   失敗する場合は同梱の『修復_初回からやり直し.command』を実行してください。"
        echo ""
    fi
}

# ============================================================
# ② Homebrew インストール（管理者のみ・パスワード先行認証つき）
# ============================================================
djvm_install_homebrew(){
    echo ""
    echo "┌──────────────────────────────────────────────────┐"
    echo "│ 📦 初回準備：基本ツール(Homebrew)を入れます        │"
    echo "│                                                  │"
    echo "│ ⚠️ この先、あなたの操作が必要な場面が 2回 あります │"
    echo "│                                                  │"
    echo "│  1) Password: と出たら                            │"
    echo "│     → Macのログインパスワードを打って Enter       │"
    echo "│       （画面には何も表示されませんが打てています）│"
    echo "│                                                  │"
    echo "│  2) Press RETURN/ENTER と出たら                   │"
    echo "│     → そのまま Enter キーを1回押す                │"
    echo "│                                                  │"
    echo "│ ⚠️ 完了まで、このウィンドウは絶対に閉じないで！    │"
    echo "│    （閉じてしまっても、修復.commandでやり直せます）│"
    echo "└──────────────────────────────────────────────────┘"
    echo ""
    # --- パスワードを「先に」済ませる（間違いならこの場で分かる）---
    echo "🔑 まずパスワードの確認です。Password: に続けて入力して Enter"
    echo "   （Macにログインする時のパスワードです。画面には表示されません）"
    if ! sudo -v; then
        echo ""
        echo "❌ パスワードの確認に失敗しました。"
        echo "   ・打つのは「Macのログインパスワード」です（Apple IDではありません）"
        echo "   ・画面に何も出なくても入力できています。ゆっくり打って Enter"
        echo "   もう一度このアイコンをダブルクリックしてやり直してください。"
        djvm_pause_exit
    fi
    echo "   ✓ パスワードOK。インストールを開始します（10分前後）..."
    # --- 認証を切らさないための番兵（長いインストール中の再入力を防ぐ）---
    ( while true; do sudo -n true 2>/dev/null; sleep 50; kill -0 "$$" 2>/dev/null || exit; done ) &
    local KEEPALIVE=$!
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    kill "$KEEPALIVE" 2>/dev/null
    [ -x /opt/homebrew/bin/brew ] && eval "$(/opt/homebrew/bin/brew shellenv)"
    [ -x /usr/local/bin/brew ]    && eval "$(/usr/local/bin/brew shellenv)"
    if command -v brew &>/dev/null; then
        echo "   ✓ Homebrew インストール完了"
        return 0
    fi
    echo "⚠️ Homebrewが入りませんでした → パスワード不要の直接ダウンロード方式に切り替えます"
    return 1
}

# ============================================================
# ③ 保険ルート：静的バイナリを直接ダウンロード（brew不要・sudo不要）
# ============================================================
djvm_dl(){  # djvm_dl <URL> <保存先>  （リトライ1回つき）
    curl -L --fail -m 600 --retry 2 -o "$2" "$1" 2>/dev/null || \
    curl -L --fail -m 600 -o "$2" "$1"
}

# yt-dlp を「入れた方法に合わせて」更新する。成功したら 0 を返す。
#  なぜ必要か: 以前は「直接DL版なら入れ直し、それ以外は brew upgrade」の2通りだけで、
#  結果を見ずに更新済みの印を付けていた。pip で入った yt-dlp（実行すると
#  "You installed yt-dlp with pip" と出る）は brew upgrade では更新されないので、
#  毎週「更新したつもり」で古いまま残り、2026-11 時点で2人とも 2026.07.04（4か月前）
#  だった。YouTube側の仕様が変わると、古い yt-dlp は全曲ダウンロードに失敗する。
#  失敗した時は印を付けないので、次に起動した時にまた試す（1日1回まで）。
# 時間制限つきで実行（macOS には timeout コマンドが無いので自前）。
# 制限を超えたら止めて 124 を返す。呼び出し側は「失敗」として先へ進む。
djvm_with_timeout(){   # djvm_with_timeout <秒> <コマンド...>
    local secs="$1"; shift
    "$@" &
    local pid=$! i=0
    while kill -0 "$pid" 2>/dev/null; do
        if [ "$i" -ge "$secs" ]; then
            pkill -TERM -P "$pid" 2>/dev/null
            kill -TERM "$pid" 2>/dev/null
            sleep 2
            pkill -KILL -P "$pid" 2>/dev/null
            kill -KILL "$pid" 2>/dev/null
            wait "$pid" 2>/dev/null
            return 124
        fi
        sleep 1; i=$((i+1))
    done
    wait "$pid"
}

djvm_update_ytdlp(){
    local yp before after py first tried vy vm ny nm age
    yp="$(command -v yt-dlp 2>/dev/null)"
    [ -n "$yp" ] || return 1
    tried="$DJVM_HOME/ytdlp_update_tried"
    if [ -f "$tried" ] && [ $(( $(date +%s) - $(stat -f %m "$tried" 2>/dev/null || echo 0) )) -lt 86400 ]; then
        return 1
    fi
    before="$(yt-dlp --version 2>/dev/null)"
    local before_eff="$before" sv0
    if [ -x "$DJVM_BIN/yt-dlp" ] && [ "$yp" != "$DJVM_BIN/yt-dlp" ]; then
        sv0="$("$DJVM_BIN/yt-dlp" --version 2>/dev/null)"
        if [ -n "$sv0" ] && [ "$(printf '%s\n%s\n' "$before" "$sv0" | sort -t. -k1,1n -k2,2n -k3,3n | tail -n 1)" = "$sv0" ]; then
            before_eff="$sv0"
        fi
    fi
    if [ -x "$DJVM_BIN/yt-dlp" ] && [ "$yp" = "$DJVM_BIN/yt-dlp" ]; then
        djvm_with_timeout 240 djvm_install_static_ytdlp >/dev/null 2>&1
    elif command -v brew >/dev/null 2>&1 && brew list yt-dlp >/dev/null 2>&1; then
        # ★2026-12-18 brew upgrade yt-dlp はやめた。
        #   brew は yt-dlp の部品（Python など）まで一緒に上げ始めることがあり、
        #   画面に何も出さないまま10分以上止まって見えた（持ち主のMacで発生）。
        #   brew の yt-dlp には触らず、ツール用の単体版（ダウンロードするだけ）を
        #   最新に保つ。ツール本体は「PATH上」と「単体版」の新しい方を自動で使う。
        local sv1 sage1=99
        sv1="$("$DJVM_BIN/yt-dlp" --version 2>/dev/null)"
        case "$sv1" in
            [0-9][0-9][0-9][0-9].[0-9]*.*)
                sy="${sv1%%.*}"; sm="${sv1#*.}"; sm="${sm%%.*}"
                sage1=$(( (10#$(date +%Y) * 12 + 10#$(date +%m)) - (10#$sy * 12 + 10#$sm) ))
                ;;
        esac
        if [ "$sage1" -ge 1 ]; then
            echo "   （ツール用の yt-dlp をダウンロードします。最大4分・止まって見えても動いています）"
            djvm_with_timeout 240 djvm_install_static_ytdlp >/dev/null 2>&1
        fi
    else
        # pip版: yt-dlp 本体の1行目（#!/…/python）が、それを入れた python
        first="$(head -n 1 "$yp" 2>/dev/null)"
        py=""
        case "$first" in
            "#!"*python*) py="${first#??}"; py="${py%% *}" ;;
        esac
        if [ -n "$py" ] && [ -x "$py" ]; then
            djvm_with_timeout 150 "$py" -m pip install -q -U --retries 1 --timeout 20 "yt-dlp[default]" >/dev/null 2>&1 \
              || djvm_with_timeout 150 "$py" -m pip install -q -U --user --retries 1 --timeout 20 "yt-dlp[default]" >/dev/null 2>&1
        fi
        # ★pip版は更新が効かないMacがある（2026-11 ancさん: 2026.07.04 のまま全曲403）。
        #   しかも 2026.11.23 以降は Python 3.11 以上が必要。Python に頼らない
        #   公式の単体版を保険ルートに置く（ツール本体は新しい方を自動で使う）。
        hash -r 2>/dev/null
        local cur; cur="$(yt-dlp --version 2>/dev/null)"
        age=0
        case "$cur" in
            [0-9][0-9][0-9][0-9].[0-9][0-9].*)
                vy="${cur%%.*}"; vm="${cur#*.}"; vm="${vm%%.*}"
                age=$(( (10#$(date +%Y) * 12 + 10#$(date +%m)) - (10#$vy * 12 + 10#$vm) ))
                ;;
            *) age=99 ;;
        esac
        if [ "$age" -ge 2 ]; then
            # 単体版（ツール本体が nightly を置く場所と同じ）がまだ新しければ触らない
            local sv sage=99
            sv="$("$DJVM_BIN/yt-dlp" --version 2>/dev/null)"
            case "$sv" in
                [0-9][0-9][0-9][0-9].[0-9]*.*)
                    sy="${sv%%.*}"; sm="${sv#*.}"; sm="${sm%%.*}"
                    sage=$(( (10#$(date +%Y) * 12 + 10#$(date +%m)) - (10#$sy * 12 + 10#$sm) ))
                    ;;
            esac
            if [ "$sage" -ge 2 ]; then
                djvm_with_timeout 240 djvm_install_static_ytdlp >/dev/null 2>&1
            fi
        fi
    fi
    hash -r 2>/dev/null
    after="$(yt-dlp --version 2>/dev/null)"
    # 単体版の方が新しければ、そちらの版で判定する
    if [ -x "$DJVM_BIN/yt-dlp" ]; then
        local sv; sv="$("$DJVM_BIN/yt-dlp" --version 2>/dev/null)"
        if [ -n "$sv" ] && { [ -z "$after" ] || [ "$(printf '%s\n%s\n' "$after" "$sv" | sort -t. -k1,1n -k2,2n -k3,3n | tail -n 1)" = "$sv" ]; }; then
            after="$sv"
        fi
    fi
    if [ -z "$after" ]; then
        echo "   ⚠️ yt-dlp の更新後に起動を確認できませんでした"
        touch "$tried" 2>/dev/null
        return 1
    fi
    if [ "$after" != "$before_eff" ]; then
        echo "   ✓ yt-dlp を更新しました（$before_eff → $after）"
        rm -f "$tried" 2>/dev/null
        return 0
    fi
    # バージョンが変わらない = もともと最新、または更新できなかった。
    # yt-dlp の版は日付（例 2026.07.04）。4か月以上前のままなら
    # 「更新できなかった」と見なして印を付けず、明日また試す。
    age=0
    case "$after" in
        [0-9][0-9][0-9][0-9].[0-9][0-9].*)
            vy="${after%%.*}"; vm="${after#*.}"; vm="${vm%%.*}"
            ny="$(date +%Y)"; nm="$(date +%m)"
            age=$(( (10#$ny * 12 + 10#$nm) - (10#$vy * 12 + 10#$vm) ))
            ;;
    esac
    if [ "$age" -ge 4 ]; then
        echo "   ⚠️ yt-dlp を更新できませんでした（$after のまま）。ダウンロードに失敗する時はお知らせください"
        touch "$tried" 2>/dev/null
        return 1
    fi
    echo "   ✓ yt-dlp は最新です（$after）"
    rm -f "$tried" 2>/dev/null
    return 0
}

djvm_install_static_ytdlp(){
    echo "📥 yt-dlp を直接ダウンロード中（約40MB）..."
    mkdir -p "$DJVM_BIN"
    if ! djvm_dl "$DJVM_YTDLP_URL" "$DJVM_BIN/yt-dlp.tmp"; then
        echo "   ❌ yt-dlp のダウンロードに失敗しました（ネット接続を確認）"; return 1
    fi
    mv -f "$DJVM_BIN/yt-dlp.tmp" "$DJVM_BIN/yt-dlp"
    chmod +x "$DJVM_BIN/yt-dlp"
    xattr -c "$DJVM_BIN/yt-dlp" 2>/dev/null
    if ! "$DJVM_BIN/yt-dlp" --version >/dev/null 2>&1; then
        codesign -s - --force "$DJVM_BIN/yt-dlp" 2>/dev/null
        "$DJVM_BIN/yt-dlp" --version >/dev/null 2>&1 || { echo "   ❌ yt-dlp が起動できません"; return 1; }
    fi
    echo "   ✓ yt-dlp $("$DJVM_BIN/yt-dlp" --version 2>/dev/null)"
}

djvm_install_static_ff(){   # djvm_install_static_ff <ffmpeg|ffprobe> <URL>
    local name="$1" url="$2"
    echo "📥 $name を直接ダウンロード中..."
    mkdir -p "$DJVM_BIN"
    local tmp="$DJVM_HOME/_dl_$name"
    rm -rf "$tmp"; mkdir -p "$tmp"
    if ! djvm_dl "$url" "$tmp/$name.zip"; then
        echo "   ❌ $name のダウンロードに失敗しました"; rm -rf "$tmp"; return 1
    fi
    if ! unzip -o -q "$tmp/$name.zip" -d "$tmp"; then
        echo "   ❌ $name の展開に失敗しました"; rm -rf "$tmp"; return 1
    fi
    # zip内のどこにあっても本体を探して所定の場所へ
    local bin
    bin="$(find "$tmp" -type f -name "$name" | head -1)"
    if [ -z "$bin" ]; then echo "   ❌ $name 本体がzip内に見つかりません"; rm -rf "$tmp"; return 1; fi
    mv -f "$bin" "$DJVM_BIN/$name"
    chmod +x "$DJVM_BIN/$name"
    xattr -c "$DJVM_BIN/$name" 2>/dev/null
    rm -rf "$tmp"
    if ! "$DJVM_BIN/$name" -version >/dev/null 2>&1; then
        codesign -s - --force "$DJVM_BIN/$name" 2>/dev/null
        "$DJVM_BIN/$name" -version >/dev/null 2>&1 || { echo "   ❌ $name が起動できません"; return 1; }
    fi
    echo "   ✓ $name OK"
}

djvm_install_static_all(){
    echo ""
    echo "🧰 パスワード不要の直接ダウンロード方式でツールを入れます..."
    local ng=""
    command -v ffmpeg  &>/dev/null || djvm_install_static_ff ffmpeg  "$DJVM_FFMPEG_URL"  || ng="1"
    command -v ffprobe &>/dev/null || djvm_install_static_ff ffprobe "$DJVM_FFPROBE_URL" || ng="1"
    command -v yt-dlp  &>/dev/null || djvm_install_static_ytdlp || ng="1"
    [ -z "$ng" ]
}

# ============================================================
# ツール確保のまとめ（brew優先 → だめなら静的フォールバック）
# ============================================================
djvm_ensure_tools(){
    # --- Homebrewが無い場合 ---
    if ! command -v brew &>/dev/null; then
        djvm_check_brew_leftover
        if groups | grep -qw admin; then
            djvm_install_homebrew   # 失敗しても続行（下で静的にフォールバック）
        else
            echo ""
            echo "ℹ️ このアカウントは管理者ではないため、Homebrewは使わず"
            echo "   パスワード不要の直接ダウンロード方式で準備します。"
        fi
    fi
    # --- brewが使えるなら従来通り ---
    if command -v brew &>/dev/null; then
        if ! command -v ffmpeg &>/dev/null || ! command -v ffprobe &>/dev/null; then
            echo "📦 ffmpeg をインストール中..."
            brew install ffmpeg || {
                rm -f /usr/local/opt/openssl@1.1 /opt/homebrew/opt/openssl@1.1 2>/dev/null
                brew uninstall --ignore-dependencies openssl@1.1 2>/dev/null
                brew cleanup 2>/dev/null; brew update 2>/dev/null
                brew install ffmpeg
            }
        fi
        if ! command -v yt-dlp &>/dev/null; then
            echo "📦 yt-dlp をインストール中..."
            brew install yt-dlp || {
                rm -f /usr/local/opt/openssl@1.1 /opt/homebrew/opt/openssl@1.1 2>/dev/null
                brew uninstall --ignore-dependencies openssl@1.1 2>/dev/null
                brew cleanup 2>/dev/null
                brew install yt-dlp
            }
        fi
    fi
    # --- まだ足りないものがあれば静的フォールバック ---
    if ! command -v ffmpeg &>/dev/null || ! command -v ffprobe &>/dev/null || ! command -v yt-dlp &>/dev/null; then
        djvm_install_static_all
    fi
    # --- YouTubeの仕様変更対策：yt-dlp を週1回だけ自動アップデート ---
    #  ★以前は「brewがある時」と「brew無し＋直接DL版」の2か所に分かれていて、
    #    「brew無し＋pip版」のMacはどちらにも当てはまらず一度も更新されなかった。
    #    入れた方法の見分けは djvm_update_ytdlp が行うので、ここは1か所にまとめる。
    #  ★印のファイル名を変えてある（ytdlp_updated → ytdlp_updated2）。
    #    古い印は「更新できていないのに付いた」ものなので、それを無視して
    #    この版が入った最初の起動で必ず1回試すため。
    if command -v yt-dlp &>/dev/null; then
        local STAMP="$DJVM_HOME/ytdlp_updated2"
        if [ ! -f "$STAMP" ] || [ $(( $(date +%s) - $(stat -f %m "$STAMP" 2>/dev/null || echo 0) )) -gt 604800 ]; then
            echo "🔄 yt-dlp を最新版に更新中（週1回の自動チェック）..."
            djvm_update_ytdlp && touch "$STAMP"
        fi
    fi
    # --- 最終確認 ---
    local miss=""
    for t in ffmpeg ffprobe yt-dlp; do command -v "$t" &>/dev/null || miss="$miss $t"; done
    if [ -n "$miss" ]; then
        echo ""
        echo "❌ 次のツールが準備できませんでした：$miss"
        echo "   ・回線を変えて（VPNオフ／テザリング等）もう一度実行"
        echo "   ・それでもダメなら『修復_初回からやり直し.command』を実行"
        echo "   💬 それでも直らなければ、この画面を写真に撮って @sousouagain へ"
        djvm_pause_exit
    fi
}

# ============================================================
# ④ Python環境（venv）とライブラリ
# ============================================================
djvm_setup_python(){    # 引数: full=重いAIライブラリも入れる / lite=静かに試すだけ
    local mode="${1:-full}"
    VENV="$HOME/.dj_video_maker_env"
    PYTHON_CMD="$VENV/bin/python3"

    # ============================================================
    #  対応Python(3.12優先)で必ずvenvを用意する（全パターン自動対応）
    #  - 3.14等で作られた壊れたvenvは問答無用で削除
    #  - 3.12/3.13/3.11/3.10 を探す → 無ければ brew で 3.12 を入れる
    #  - brew自体が無ければ brew を入れてから 3.12 を入れる
    #  - 3.14系のシステムpythonには絶対フォールバックしない
    # ============================================================
    _djvm_is_supported_ver(){   # 引数のpython実行体が 3.10〜3.13 か
        local pybin="$1" v
        v="$("$pybin" -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null)"
        case "$v" in 3.10|3.11|3.12|3.13) return 0;; *) return 1;; esac
    }

    # --- 既存venvが対応外(3.14等)なら削除して作り直す ---
    if [ -x "$PYTHON_CMD" ]; then
        if ! _djvm_is_supported_ver "$PYTHON_CMD"; then
            local badver
            badver="$("$PYTHON_CMD" -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null)"
            echo "🔁 現在のPython($badver)は音声解析ライブラリ非対応のため、対応版で作り直します..."
            rm -rf "$VENV"
        fi
    fi

    if [ ! -x "$PYTHON_CMD" ]; then
        echo "🐍 Python環境を構築中（対応版のPythonを用意します）..."

        # 対応版Pythonを探す（3.12最優先→3.13→3.11→3.10）。3.14系は候補にしない。
        _djvm_find_py(){
            local cand dir
            for cand in python3.12 python3.13 python3.11 python3.10; do
                for dir in /opt/homebrew/bin /usr/local/bin /usr/bin; do
                    [ -x "$dir/$cand" ] && { echo "$dir/$cand"; return 0; }
                done
                command -v "$cand" &>/dev/null && { command -v "$cand"; return 0; }
            done
            return 1
        }

        BASE_PY="$(_djvm_find_py)"

        # 見つからなければ brew で 3.12 を入れる（brewが無ければ brew から入れる）
        if [ -z "$BASE_PY" ]; then
            if ! command -v brew &>/dev/null; then
                echo "📦 まず Homebrew を用意します（初回のみ・パスワードを求められます）..."
                if groups | grep -qw admin; then
                    # sudo先行認証（見えないが入力できている旨は事前に案内済み）
                    sudo -v 2>/dev/null
                    ( while true; do sudo -n true 2>/dev/null; sleep 50; kill -0 "$$" 2>/dev/null || exit; done ) &
                    local _ka=$!
                    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" </dev/null
                    kill "$_ka" 2>/dev/null
                    [ -x /opt/homebrew/bin/brew ] && eval "$(/opt/homebrew/bin/brew shellenv)"
                    [ -x /usr/local/bin/brew ]    && eval "$(/usr/local/bin/brew shellenv)"
                fi
            fi
            if command -v brew &>/dev/null; then
                echo "📦 対応版の Python(3.12) を用意しています（数分かかります）..."
                brew install python@3.12 2>/dev/null
                for dir in /opt/homebrew/bin /usr/local/bin; do
                    [ -x "$dir/python3.12" ] && { BASE_PY="$dir/python3.12"; break; }
                done
            fi
        fi

        # まだ無ければ、システムのpython3が“対応版の時だけ”最後の手段に
        if [ -z "$BASE_PY" ] && command -v python3 &>/dev/null && _djvm_is_supported_ver "$(command -v python3)"; then
            BASE_PY="$(command -v python3)"
        fi

        if [ -z "$BASE_PY" ]; then
            echo ""
            echo "❌ 音声解析に使える Python(3.10〜3.13) を用意できませんでした。"
            echo "   お手数ですが、ターミナルで次を実行してから、もう一度お試しください："
            echo "       brew install python@3.12"
            echo "   （Homebrew未導入なら、先に『修復_初回からやり直し.command』を実行）"
            djvm_pause_exit
        fi

        echo "   使用するPython: $("$BASE_PY" --version 2>&1)"
        "$BASE_PY" -m venv "$VENV"

        # venvが3.14等になっていないか最終ガード（万一の取り違え防止）
        if [ -x "$PYTHON_CMD" ] && ! _djvm_is_supported_ver "$PYTHON_CMD"; then
            echo "⚠️ 作成したPython環境が対応版になりませんでした。作り直しの上、中断します。"
            rm -rf "$VENV"; djvm_pause_exit
        fi
        if [ ! -x "$PYTHON_CMD" ]; then
            echo "❌ Python環境の作成に失敗しました。"
            echo "   ターミナルで xcode-select --install を実行して開発ツールを入れ、"
            echo "   完了後にもう一度このアイコンをダブルクリックしてください。"
            djvm_pause_exit
        fi
    fi
    if ! "$PYTHON_CMD" -c "import numpy, scipy, mutagen, PIL, librosa, fastdtw" &>/dev/null; then
        echo "📦 基本ライブラリをインストール中（初回・数分）..."
        # pipを最新化（古いpipは新しい完成品(wheel)を認識できずビルドに落ちるため必須）
        "$PYTHON_CMD" -m pip install --quiet --no-input --upgrade pip setuptools wheel
        # ★Intel Mac対策：librosaが依存する numba/llvmlite を、
        #   Intel(x86_64)でもApple Siliconでも完成品(wheel)が確実にあるバージョンに固定して先に入れる。
        #   （最新のllvmliteはIntel Mac用の完成品macOS wheelが無く、ビルドに落ちるため）
        #   numba 0.61.2 → llvmlite 0.44.0：両アーキで cp310〜cp313 の完成品あり。
        "$PYTHON_CMD" -m pip install --only-binary=:all: --no-input \
              "llvmlite==0.44.0" "numba==0.61.2" 2>/tmp/djvm_pip.log \
          || "$PYTHON_CMD" -m pip install --only-binary=:all: --no-input "numba<0.62" 2>>/tmp/djvm_pip.log
        # 【グループA】重いC拡張ライブラリ＝完成品(wheel)のみ許可（ビルド地獄を防ぐ）。
        #   ★numpy/scipyはバージョン固定が必須。無指定だと scipy 最新(1.18+)が
        #     numpy>=2.0 を要求して入るが、後段の mediapipe(0.10.21)が numpy<2 を
        #     要求して numpy を 1.26 に落とすため、scipyが壊れて import 不能になる。
        #     → 最初から numpy<2 と両立する numpy 1.26.4 / scipy 1.17.1 に固定して、
        #       mediapipe導入後も衝突しない状態を作る（Intel/Silicon共通）。
        #   scipy 1.17.1 は numpy>=1.26.4,<2.7 を要求 → 1.26.4 とちょうど両立。
        "$PYTHON_CMD" -m pip install --only-binary=:all: --no-input \
              "numpy==1.26.4" "scipy==1.17.1" librosa 2>>/tmp/djvm_pip.log
        # 【グループB】軽い/純Python寄り＝完成品が無くてもソースでOK（コンパイラ不要か軽微）。
        #   fastdtwは全アーキで新しめの完成品が無いが、ソースで問題なく入る（確認済み）。
        "$PYTHON_CMD" -m pip install --no-input \
              mutagen Pillow fastdtw 2>>/tmp/djvm_pip.log
        # --- 本当に使えるか最終確認（必須のものだけ厳しくチェック）---
        if ! "$PYTHON_CMD" -c "import numpy, scipy, mutagen, librosa" &>/dev/null; then
            echo ""
            echo "❌ 音楽解析に必要なライブラリが用意できませんでした。"
            # 原因を分かりやすく振り分けて案内
            pyver="$("$PYTHON_CMD" -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null)"
            if grep -qi "llvmlite\|numba\|Failed building wheel" /tmp/djvm_pip.log 2>/dev/null; then
                echo "   原因：この環境向けの音声解析部品(llvmlite/numba)の準備に失敗しました。"
                echo "   ネット接続（VPNオフ・別回線）を確認して、もう一度お試しください。"
                echo "   💬 何度も失敗する場合は、この画面を写真に撮って @sousouagain へ送ってください。"
            else
                echo "   ネット接続を確認して、もう一度お試しください（VPNオフ／別回線も有効）。"
                echo "   💬 何度も失敗する場合は、この画面を写真に撮って @sousouagain へ送ってください。"
            fi
            djvm_pause_exit
        fi
    fi
    if [ "$mode" = "full" ]; then
        if ! "$PYTHON_CMD" -c "import torch, demucs" &>/dev/null; then
            echo ""
            echo "🧠 高精度リップシンク用のAIを準備しています。"
            echo "   数GBのダウンロードがあり、回線によっては 10〜30分 かかります。"
            echo "   ☕️ 進捗バーが動いている間はそのままお待ちください（初回だけ・閉じないで）"
            echo ""
            "$PYTHON_CMD" -m pip install --no-input demucs \
              || "$PYTHON_CMD" -m pip install --no-input demucs \
              || echo "   （高精度ライブラリは入りませんでした → 従来方式で動きます）"
        fi
        # ★transformers/torchaudio はバージョン固定。固定しないと transformers が
        # 起動のたびに tokenizers を別版へ入れ替え、次回また不整合→再インストール…と
        # 波形一致の曲でも毎回の起動が重くなる。既に入っていれば触らない。
        # ★"numpy<2" も必ず併記する。これが無いと transformers の依存解決が
        #   numpy>=1.17 を最新(2.x)で満たそうとし、mediapipe/numba が要求する
        #   numpy<2 を壊す（実機で numpy 2.5 に飛んで mediapipe が動かなくなった）。
        if ! "$PYTHON_CMD" -c "import transformers, torchaudio" &>/dev/null; then
            "$PYTHON_CMD" -m pip install --no-input "numpy<2" "transformers==4.44.2" "tokenizers>=0.19,<0.20" torchaudio \
              || "$PYTHON_CMD" -m pip install --no-input "numpy<2" "transformers==4.44.2" "tokenizers>=0.19,<0.20" torchaudio \
              || echo "   （HuBERT用ライブラリは入りませんでした → MFCC/従来方式で動きます）"
        fi
        if ! "$PYTHON_CMD" -c "import faster_whisper" &>/dev/null; then
            "$PYTHON_CMD" -m pip install --no-input faster-whisper \
              || "$PYTHON_CMD" -m pip install --no-input faster-whisper \
              || echo "   （Whisper単語アライメントは入りませんでした → その段はスキップして動きます）"
        fi
        if [ "${DJVM_INSTALL_WHISPERX:-0}" = "1" ]; then
            if ! "$PYTHON_CMD" -c "import whisperx" &>/dev/null; then
                "$PYTHON_CMD" -m pip install --no-input whisperx \
                  || echo "   （WhisperXは入りませんでした → faster-whisperで単語アライメントします）"
            fi
        fi
        # ★mediapipeは 0.10.31以降のmacOS wheelから旧solutions API(face_mesh)が
        #   削除された。DJ Video Makerの口元解析は face_mesh を使い、新Tasks APIは
        #   macOSでMetal初期化に失敗してプロセスごと落ちる環境があるため使わない。
        #   → 口元解析が動く最後のバージョン 0.10.21 に固定する(universal2＝Intel/Silicon両対応)。
        #   solutionsが無い版が既に入っている場合は入れ直す。
        if ! "$PYTHON_CMD" -c "import mediapipe.python.solutions.face_mesh, cv2" &>/dev/null; then
            echo "   🔧 口元解析ライブラリ(mediapipe)を対応版に調整中..."
            # mediapipeは jax / jaxlib を必須依存に書いているが、口元解析
            # (legacy solutions face_mesh)はjaxを一切importしない（実測確認済み）。
            # jaxlibにはIntel Mac(x86_64)版wheelが無く、依存解決が延々と過去へ遡って
            # 失敗/長時間化するため、--no-deps で入れて必要な物だけ自分で足す。
            # これでIntel/Apple Siliconのどちらでも同じ手順で確実に入る。
            "$PYTHON_CMD" -m pip install --no-input --force-reinstall --no-deps "mediapipe==0.10.21" 2>>/tmp/djvm_pip.log
            "$PYTHON_CMD" -m pip install --no-input "numpy<2" "protobuf<5,>=4.25.3" absl-py attrs flatbuffers sounddevice sentencepiece matplotlib opencv-python opencv-contrib-python 2>>/tmp/djvm_pip.log || echo "   （口の動き解析ライブラリは入りませんでした → 人物カットは安全のため背景に置き換わります）"
        fi
        if ! "$PYTHON_CMD" -c "import mediapipe.python.solutions.face_mesh" &>/dev/null; then
            echo "   ⚠️ 口元解析(mediapipe face_mesh)が使えません。"
            echo "      → 人物が映るカットは安全のため背景に置き換わります。"
            echo "      復旧するには次を実行してください:"
            echo "      $PYTHON_CMD -m pip install --force-reinstall \"mediapipe==0.10.21\""
        fi
    else
        "$PYTHON_CMD" -c "import mediapipe.python.solutions.face_mesh, cv2" 2>/dev/null || { "$PYTHON_CMD" -m pip install --no-input --force-reinstall --no-deps "mediapipe==0.10.21" 2>/dev/null; "$PYTHON_CMD" -m pip install --no-input "numpy<2" "protobuf<5,>=4.25.3" absl-py attrs flatbuffers sounddevice sentencepiece matplotlib opencv-python opencv-contrib-python 2>/dev/null; } || true
        "$PYTHON_CMD" -c "import demucs" 2>/dev/null || "$PYTHON_CMD" -m pip install --no-input demucs 2>/dev/null || true
        "$PYTHON_CMD" -c "import faster_whisper" 2>/dev/null || "$PYTHON_CMD" -m pip install --no-input faster-whisper 2>/dev/null || true
    fi
    export DJVM_PYTHON="$PYTHON_CMD"
}

# ============================================================
# ⑤ 最終検証
# ============================================================
djvm_verify(){
    local miss=""
    for t in ffmpeg ffprobe yt-dlp; do command -v "$t" &>/dev/null || miss="$miss $t"; done
    "$PYTHON_CMD" -c "import numpy, scipy, librosa" 2>/dev/null || miss="$miss pythonライブラリ"
    if [ -n "$miss" ]; then
        echo ""
        echo "❌ セットアップが完了していません。次が使えません：$miss"
        echo "   ネット接続（VPNオフ・別回線も試す）を確認して、"
        echo "   もう一度このアイコンをダブルクリックしてください。"
        echo "   何度も失敗する場合は『修復_初回からやり直し.command』を実行してください。"
        echo ""
        echo "   💬 それでも直らない時は、この画面を写真に撮って"
        echo "      配布元（@sousouagain）に送ってください。すぐ直します。"
        djvm_pause_exit
    fi
}

# ============================================================
# ひとまとめ（各.commandはこれを呼ぶだけ）
#   djvm_full_setup full   … ターミナル版（AIライブラリも入れる）
#   djvm_full_setup lite   … サーバー版（AIは静かに試すだけ）
# ============================================================
djvm_notice_intel(){
    # ★Intel Mac には MPS（Apple Silicon の GPU 処理）が無いため、
    #   Demucs のボーカル分離と HuBERT の特徴抽出が全てCPUで走る。
    #   失敗はしないが体感で数倍遅くなるので、「固まった」と誤解される前に伝える。
    #   ライブラリはIntel向けwheelが揃っていることを確認済み（動作自体は問題ない）。
    if [ "$(uname -m 2>/dev/null)" = "x86_64" ]; then
        echo ""
        echo "  ℹ️ このMacはIntel製です。GPU処理（Apple Silicon専用）が使えないため、"
        echo "     動画1本あたりの作成時間が長めになります（失敗ではありません）。"
        echo "     途中で止まったように見えても、そのままお待ちください。"
    fi
}


djvm_full_setup(){
    djvm_light_cleanup
    djvm_check_network
    djvm_check_clt
    djvm_ensure_tools
    djvm_setup_python "${1:-full}"
    djvm_verify
    djvm_notice_intel
}


# ============================================================
#  ⑥ 起動ファイル(.command)の自動更新
# ============================================================
# なぜ別扱いが必要か:
#   本体の自動更新(djvm_auto_update)は .py だけを更新し、.command は
#   意図的に除外している。実行中のスクリプトを cp で上書きすると、bash が
#   読み込み途中のバイト位置から新しい内容を読んでしまい、スクリプトが壊れるため。
#   その結果、ランチャー側のバグ（例: 利用ログURLの欠落）は配布後に一切直せず、
#   全員へ個別に「差し替えて」と頼むしかなかった。
#
# ここでの解決:
#   ・実行中でない .command … 普通に cp で更新（安全）
#   ・実行中の .command     … mv で差し替える。mv は inode を入れ替えるだけなので、
#                            実行中の bash は開いたままの古い内容を最後まで
#                            安全に読み続けられる。そのうえで exec し直し、
#                            新しい版をその場から適用する。
#   ・無限ループ防止に DJVM_SELF_UPDATED を使う（exec 後は再実行しない）
#   ・失敗・オフライン・取得できない時は、何もせず静かに続行（起動は止めない）
#
# この関数自体は setup_common.sh にある＝自動更新の対象なので、
# 将来この仕組みにバグが見つかっても自動で配れる。
djvm_self_update(){
    local DIR="${1:-$(cd "$(dirname "$0")" && pwd)}"
    local BASE="https://raw.githubusercontent.com/DJSOPY/DJ_Video_Maker/main"

    # exec で戻ってきた時は、もう更新済みなので何もしない
    [ -n "$DJVM_SELF_UPDATED" ] && return 0
    # 利用者が自動更新を止めている時は尊重する
    [ -f "$DIR/.no_autoupdate" ] && return 0
    # オフラインなら静かにスキップ
    curl -m 8 -s -o /dev/null -I "https://raw.githubusercontent.com" 2>/dev/null || return 0

    # 実行中のファイルを名前ではなく実体(inode)で判定する。
    # macOSは同じ名前でも正規化(NFC/NFD)が違うことがあり、文字列比較だと外れる。
    local SELF_PATH
    SELF_PATH="$(cd "$(dirname "$0")" 2>/dev/null && pwd)/$(basename "$0")"

    # 「URLエンコード名<TAB>ローカル名」。GitHubはNFD正規化で保存されている。
    local PAIRS='%E3%81%93%E3%82%8C%E3%82%92%E3%82%BF%E3%82%99%E3%83%95%E3%82%99%E3%83%AB%E3%82%AF%E3%83%AA%E3%83%83%E3%82%AF%EF%BC%81.command	これをダブルクリック！.command
DJ_Video_Maker.command	DJ_Video_Maker.command
DJ_Video_Maker_URL.command	DJ_Video_Maker_URL.command
%E4%BF%AE%E5%BE%A9_%E5%88%9D%E5%9B%9E%E3%81%8B%E3%82%89%E3%82%84%E3%82%8A%E7%9B%B4%E3%81%97.command	修復_初回からやり直し.command
%E6%9C%80%E5%88%9D%E3%81%AB%E3%81%93%E3%82%8C%E3%82%92%E5%AE%9F%E8%A1%8C.command	最初にこれを実行.command
%E6%9C%80%E6%96%B0%E7%89%88%E3%81%AB%E3%82%A2%E3%83%83%E3%83%95%E3%82%9A%E3%83%86%E3%82%99%E3%83%BC%E3%83%88.command	最新版にアップデート.command'

    local TMP; TMP="$(mktemp -d 2>/dev/null)" || return 0
    local self_new="" others=0 enc name

    while IFS=$'\t' read -r enc name; do
        [ -n "$enc" ] && [ -n "$name" ] || continue
        # そのフォルダに無いランチャーは、勝手に増やさない（配布構成を変えない）
        [ -f "$DIR/$name" ] || continue
        curl -fsSL -m 30 "$BASE/$enc" -o "$TMP/dl" 2>/dev/null || continue
        [ -s "$TMP/dl" ] || continue
        cmp -s "$TMP/dl" "$DIR/$name" && continue   # 変更なし

        if [ "$DIR/$name" -ef "$SELF_PATH" ]; then
            # 実行中 → cp で上書きしてはいけない。最後に mv で差し替える。
            mv "$TMP/dl" "$TMP/self_new" 2>/dev/null && self_new="$TMP/self_new"
        else
            cp "$TMP/dl" "$DIR/$name" 2>/dev/null && chmod +x "$DIR/$name" 2>/dev/null \
                && others=$((others+1))
        fi
    done <<< "$PAIRS"

    [ "$others" -gt 0 ] && echo "   ⬆️ 起動ファイル ${others}個を更新しました"

    if [ -n "$self_new" ]; then
        echo "   ⬆️ この起動ファイル自体が新しくなりました。開き直します..."
        # mv は inode の差し替えなので、実行中のbashは古い内容を読み続けられる
        if mv "$self_new" "$SELF_PATH" 2>/dev/null; then
            chmod +x "$SELF_PATH" 2>/dev/null
            rm -rf "$TMP" 2>/dev/null
            export DJVM_SELF_UPDATED=1
            exec bash "$SELF_PATH" "$@"
        fi
        echo "   （差し替えに失敗したので、今のバージョンのまま続行します）"
    fi
    rm -rf "$TMP" 2>/dev/null
    return 0
}
