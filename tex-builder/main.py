import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PREAMBLE_PATH = BASE_DIR / "preamble.tex"
SYSTEM_INST_PATH = BASE_DIR / "system_instruction.txt"
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "output"))
WORK_DIR = Path("/tmp/tex_builder_work")
TAIPEI_TZ = timezone(timedelta(hours=8))

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MIME_BY_EXT = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
DEFAULT_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3-flash-preview",
]
RETRY_HTTP_CODES = {429, 500, 502, 503, 504}


def natural_sort_key(text: str) -> list:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def escape_drive_query_value(val: str) -> str:
    return val.replace("\\", "\\\\").replace("'", "\\'")


def sanitize_stem(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", name.strip())
    return cleaned.strip("_") or "exam_output"


def build_output_stem(exam_name: str, exam_file: dict) -> tuple[str, str]:
    """回傳 (輸出檔名 stem, 日期前綴來源說明)。統一只保留前 8 碼 YYYYMMDD。"""
    base_stem = sanitize_stem(exam_name)
    file_stem = sanitize_stem(Path(exam_file.get("name", "")).stem)

    # 考卷名已帶「日期 + 6 碼時間」（如 20261220_020231_...）→ 只留前 8 碼日期
    m_ts = re.match(r"^(\d{8})_?\d{6}_(.+)$", base_stem)
    if m_ts:
        return f"{m_ts.group(1)}_{m_ts.group(2)}", f"沿用考卷名日期並只留前 8 碼（{m_ts.group(1)}）"

    # 考卷名已帶 8 碼日期（如 20261220_...）→ 直接保留
    m_date = re.match(r"^(\d{8})_(.+)$", base_stem)
    if m_date:
        return base_stem, f"沿用考卷名日期前綴（{m_date.group(1)}）"

    # 對應原檔名若帶日期（含可選的 6 碼時間）→ 只取前 8 碼補在最前面
    m_file = re.match(r"^(\d{8})(?:_?\d{6})?_", file_stem)
    if m_file:
        return f"{m_file.group(1)}_{base_stem}", f"沿用原檔日期前綴前 8 碼（{m_file.group(1)}）"

    for field_name in ("createdTime", "modifiedTime"):
        raw_ts = exam_file.get(field_name) or ""
        if not raw_ts:
            continue
        try:
            dt_utc = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            date_prefix = dt_utc.astimezone(TAIPEI_TZ).strftime("%Y%m%d")
            return f"{date_prefix}_{base_stem}", f"Google Drive {field_name}（台灣時間 {date_prefix}）"
        except ValueError:
            pass

    date_prefix = datetime.now(TAIPEI_TZ).strftime("%Y%m%d")
    return f"{date_prefix}_{base_stem}", f"執行當日台灣時間（{date_prefix}）"


def get_access_token() -> str:
    client_id = os.environ["GOOGLE_CLIENT_ID"].strip()
    client_secret = os.environ["GOOGLE_CLIENT_SECRET"].strip()
    refresh_token = os.environ["GOOGLE_REFRESH_TOKEN"].strip()

    data = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        "https://oauth2.googleapis.com/token",
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    token = payload.get("access_token", "")
    if not token:
        raise RuntimeError(f"無法取得 Google OAuth access_token：{payload}")
    return token


def drive_list_children(
    access_token: str,
    folder_id: str,
    folders_only: bool | None = None,
) -> list[dict]:
    fid = escape_drive_query_value(folder_id)
    clauses = [f"'{fid}' in parents", "trashed = false"]
    if folders_only is True:
        clauses.append("mimeType = 'application/vnd.google-apps.folder'")
    elif folders_only is False:
        clauses.append("mimeType != 'application/vnd.google-apps.folder'")
    query = " and ".join(clauses)

    items: list[dict] = []
    page_token = None
    while True:
        params = {
            "q": query,
            "fields": "nextPageToken,files(id,name,mimeType,createdTime,modifiedTime)",
            "pageSize": "1000",
            "orderBy": "modifiedTime desc",
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        if page_token:
            params["pageToken"] = page_token
        url = f"https://www.googleapis.com/drive/v3/files?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        items.extend(payload.get("files", []))
        page_token = payload.get("nextPageToken")
        if not page_token:
            break
    return items


def drive_download_file(access_token: str, file_id: str, dest_path: Path) -> None:
    url = (
        f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(file_id)}"
        "?alt=media&supportsAllDrives=true"
    )
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {access_token}"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        dest_path.write_bytes(resp.read())


def find_matching_exam_file(exam_name: str, processed_files: list[dict]) -> dict | None:
    exact = [f for f in processed_files if Path(f["name"]).stem == exam_name]
    if exact:
        exact.sort(key=lambda f: (0 if f["name"].lower().endswith(".pdf") else 1, f["name"]))
        return exact[0]

    # 後備：若原檔前面帶有時間戳前綴（例如 20261220_020231_<考卷名>.pdf）
    suffix_matches = [
        f for f in processed_files if Path(f["name"]).stem.endswith("_" + exam_name)
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    return None


def resolve_exam_assets(
    access_token: str,
    fig_root_id: str,
    processed_folder_id: str,
    requested_name: str,
) -> tuple[str, dict, dict | None]:
    fig_folders = drive_list_children(access_token, fig_root_id, folders_only=True)
    processed_files = drive_list_children(access_token, processed_folder_id, folders_only=False)

    print(f"02_已提取圖片 子資料夾數：{len(fig_folders)}")
    print(f"03_已處理原檔 檔案數：{len(processed_files)}")

    if requested_name:
        target = requested_name.strip()
        if Path(target).suffix.lower() in MIME_BY_EXT:
            target = Path(target).stem
        exam_file = find_matching_exam_file(target, processed_files)
        if not exam_file:
            samples = [f["name"] for f in processed_files[:10]]
            raise RuntimeError(
                f"在 03_已處理原檔 找不到對應原檔：{target}\n前幾筆檔名參考：{samples}"
            )
        fig_folder = next((d for d in fig_folders if d["name"] == target), None)
        return target, exam_file, fig_folder

    # 未指定考卷名時，自動選取 02_已提取圖片 中最新且能對應到原檔的資料夾
    for folder in fig_folders:
        exam_file = find_matching_exam_file(folder["name"], processed_files)
        if exam_file:
            print(f"未指定考卷名，自動選用最新資料夾：{folder['name']}")
            return folder["name"], exam_file, folder

    raise RuntimeError(
        "未指定 EXAM_NAME，且找不到可同時對應 02_已提取圖片 與 03_已處理原檔 的考卷。"
    )


def render_exam_pages(exam_path: Path, mime_type: str, pages_dir: Path) -> list[tuple[Path, str]]:
    pages_dir.mkdir(parents=True, exist_ok=True)
    ext = exam_path.suffix.lower()
    if "pdf" in mime_type.lower() or ext == ".pdf":
        raw_head = exam_path.read_bytes()[:32].lstrip()
        if not raw_head.startswith(b"%PDF-"):
            raise RuntimeError(f"下載的原檔不是合法 PDF（檔頭：{raw_head!r}）。")
        res = subprocess.run(
            ["pdftoppm", "-png", "-r", "250", str(exam_path), str(pages_dir / "page")],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"pdftoppm 轉圖失敗：{res.stderr}")
        page_files = sorted(pages_dir.glob("page-*.png"), key=lambda p: natural_sort_key(p.name))
        if not page_files:
            raise RuntimeError("pdftoppm 未產出任何頁面圖片。")
        return [(p, "image/png") for p in page_files]

    img_mime = MIME_BY_EXT.get(ext, mime_type or "image/png")
    return [(exam_path, img_mime)]


def call_gemini_with_retry(
    api_key: str,
    models: list[str],
    system_text: str,
    parts: list[dict],
    backoffs: tuple[int, ...] = (5, 15, 30, 60),
    timeout_sec: int = 240,
) -> tuple[str, str]:
    last_err = ""
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = json.dumps(
            {
                "systemInstruction": {"parts": [{"text": system_text}]},
                "contents": [{"parts": parts}],
                "generationConfig": {"temperature": 0.1},
            }
        ).encode("utf-8")

        for attempt in range(len(backoffs) + 1):
            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    result = json.loads(resp.read().decode("utf-8"))
                candidates = result.get("candidates") or []
                if not candidates:
                    raise RuntimeError(f"回應缺少 candidates：{result}")
                finish_reason = candidates[0].get("finishReason", "")
                if finish_reason == "MAX_TOKENS":
                    print(f"    [警告] {model} 輸出疑似被截斷（finishReason=MAX_TOKENS）。")
                resp_parts = candidates[0].get("content", {}).get("parts", [])
                text_chunks = [
                    p.get("text", "")
                    for p in resp_parts
                    if p.get("text") and not p.get("thought")
                ]
                text = "\n".join(text_chunks).strip()
                if not text:
                    raise RuntimeError(f"{model} 回傳空白內容。")
                return text, model
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                last_err = f"{model} HTTP {exc.code}: {err_body[:300]}"
                if exc.code in RETRY_HTTP_CODES and attempt < len(backoffs):
                    wait_s = backoffs[attempt]
                    print(f"    [重試] {model} HTTP {exc.code}，等待 {wait_s} 秒…")
                    time.sleep(wait_s)
                    continue
                print(f"    [跳過] {last_err}")
                break
            except Exception as exc:
                last_err = f"{model} 例外：{exc}"
                err_text = str(exc).lower()
                retryable = any(k in err_text for k in ("timeout", "timed out", "temporar", "reset", "503", "429"))
                if retryable and attempt < len(backoffs):
                    wait_s = backoffs[attempt]
                    print(f"    [重試] {last_err[:150]}，等待 {wait_s} 秒…")
                    time.sleep(wait_s)
                    continue
                print(f"    [跳過] {last_err}")
                break

    raise RuntimeError(f"所有 Gemini 模型皆呼叫失敗：{last_err}")


def strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def _merge_coord_ul(match: re.Match) -> str:
    parts = re.findall(r"\\ul\{\s*(?:\\;\s*)?([^{}]+?)(?:\s*\\;)?\s*\}", match.group(0))
    return r"\ul{\;\left(" + ", ".join(p.strip() for p in parts) + r"\right)\;}"


def sanitize_and_validate_body(raw_text: str, fig_names: list[str]) -> tuple[str, list[str], list[str], list[str]]:
    code = strip_markdown_fence(raw_text)
    warnings: list[str] = []

    if r"\begin{document}" in code:
        warnings.append("偵測到 AI 誤輸出 \\begin{document}，已自動擷取內文。")
        code = code.split(r"\begin{document}", 1)[1]
    if r"\end{document}" in code:
        warnings.append("偵測到 AI 誤輸出 \\end{document}，已自動截去結尾。")
        code = code.split(r"\end{document}", 1)[0]
    code = re.sub(r"^\s*\\documentclass[^\n]*\n?", "", code, flags=re.MULTILINE).strip()

    # 防呆：移除不應出現的答案區塊
    if r"\begin{ansblock}" in code:
        warnings.append("偵測到 ansblock，已自動移除。")
        code = re.sub(r"\\begin\{ansblock\}.*?\\end\{ansblock\}", "", code, flags=re.DOTALL)
    if r"\ansis" in code:
        warnings.append("偵測到 \\ansis 指令，請人工檢查是否混入答案。")

    # 防呆：將未定義的 \vv{} 轉為前導檔定義的 \sv{} / \vs{}
    if r"\vv{" in code:
        warnings.append("偵測到 \\vv{}，已自動轉為 \\sv{}／\\vs{}。")
        code = re.sub(r"\\vv\{\s*([A-Za-z])\s*\}", r"\\sv{\1}", code)
        code = re.sub(r"\\vv\{([^{}]+)\}", r"\\vs{\1}", code)

    # 防呆：將 \vec{} 轉為前導檔定義的 \sv{} / \vs{}
    if r"\vec{" in code:
        warnings.append("偵測到 \\vec{}，已自動轉為 \\sv{}／\\vs{}。")
        code = re.sub(r"\\vec\{\s*([A-Za-z])\s*\}", r"\\sv{\1}", code)
        code = re.sub(r"\\vec\{([^{}]+)\}", r"\\vs{\1}", code)

    # \overrightarrow{} 可能是向量也可能是射線，先記進報告提醒，避免誤改
    if r"\overrightarrow{" in code:
        warnings.append("偵測到 \\overrightarrow{}，請確認是否為向量（應改 \\vs{}）或射線（應改 \\ray{}）。")

    # 沿用既有防呆規則
    code = re.sub(r"(\\q[ \t]+)\d+[.．、][ \t]*", r"\1", code)
    code = code.replace("多重選擇題", "多選題")
    code = re.sub(
        r"(?:\\left)?\(\s*\\ul\{[^{}]+\}(?:\s*,\s*\\ul\{[^{}]+\})+\s*(?:\\right)?\)",
        _merge_coord_ul,
        code,
    )

    # 檢查並正規化插圖巨集（\figright / \figbelow / \figcap / \includegraphics）檔名
    fig_set = set(fig_names)
    used_figs: list[str] = []
    missing_figs: list[str] = []

    def _check_inc(match: re.Match) -> str:
        prefix, fname = match.group(1), match.group(2).strip()
        if fname.startswith("figs/"):
            fname = fname[len("figs/"):]
        if fname in fig_set:
            used_figs.append(fname)
            return f"{prefix}{{{fname}}}"
        missing_figs.append(fname)
        return f"% 缺圖（找不到檔案：{fname}）\n"

    code = re.sub(
        r"(\\(?:includegraphics|figright|figbelow|figcap|opimg)(?:\[[^\]]*\])?)\s*\{([^}]+)\}",
        _check_inc,
        code,
    )

    if missing_figs:
        warnings.append(f"以下插圖在 02_已提取圖片 中找不到，已先註解避免編譯中斷：{missing_figs}")

    unused_figs = [name for name in fig_names if name not in set(used_figs)]
    if unused_figs:
        warnings.append(f"以下已切圖片未被引用進 .tex：{unused_figs}")

    dup_figs = sorted({name for name in used_figs if used_figs.count(name) > 1})
    if dup_figs:
        warnings.append(f"以下圖片被引用超過一次，請確認是否正確：{dup_figs}")

    if code.count(r"\begin{itemize}") != code.count(r"\end{itemize}"):
        warnings.append("警告：\\begin{itemize} 與 \\end{itemize} 數量不一致，編譯可能失敗。")

    return code.strip(), used_figs, missing_figs, warnings


def write_github_output(values: dict[str, str]) -> None:
    output_file = os.environ.get("GITHUB_OUTPUT", "").strip()
    if not output_file:
        return
    with open(output_file, "a", encoding="utf-8") as f:
        for k, v in values.items():
            clean_v = str(v).replace("\r", " ").replace("\n", " ")
            f.write(f"{k}={clean_v}\n")


def main() -> None:
    api_key = os.environ["GEMINI_API_KEY"].strip()
    fig_root_id = os.environ["FOLDER_ID_OUTPUT"].strip()
    processed_folder_id = os.environ["FOLDER_ID_PROCESSED"].strip()
    requested_name = os.environ.get("EXAM_NAME", "").strip()

    env_models = os.environ.get("GEMINI_MODEL", "").strip()
    models = [m.strip() for m in env_models.split(",") if m.strip()] or DEFAULT_MODELS

    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    figs_out_dir = OUTPUT_DIR / "figs"
    figs_out_dir.mkdir(parents=True, exist_ok=True)

    print("1. 取得 Google Drive 存取權杖並定位考卷…")
    access_token = get_access_token()
    exam_name, exam_file, fig_folder = resolve_exam_assets(
        access_token, fig_root_id, processed_folder_id, requested_name
    )
    print(f"目標考卷：{exam_name}")
    print(f"對應原檔：{exam_file['name']} (ID: {exam_file['id']})")

    # 下載原檔並轉頁面 PNG
    exam_path = WORK_DIR / exam_file["name"]
    drive_download_file(access_token, exam_file["id"], exam_path)
    pages = render_exam_pages(exam_path, exam_file.get("mimeType", ""), WORK_DIR / "pages")
    print(f"原檔已轉為 {len(pages)} 張頁面圖片。")

    # 下載裁切圖片
    fig_names: list[str] = []
    if fig_folder:
        children = drive_list_children(access_token, fig_folder["id"], folders_only=False)
        img_children = [
            c for c in children if Path(c["name"]).suffix.lower() in IMAGE_EXTS
        ]
        img_children.sort(key=lambda c: natural_sort_key(c["name"]))
        for item in img_children:
            dest = figs_out_dir / item["name"]
            drive_download_file(access_token, item["id"], dest)
            fig_names.append(item["name"])
        print(f"已從 {fig_folder['name']} 下載 {len(fig_names)} 張附圖：{fig_names}")
    else:
        print("02_已提取圖片 中找不到同名子資料夾，本次以無附圖方式轉檔。")

    preamble = PREAMBLE_PATH.read_text(encoding="utf-8").strip()
    sys_inst = SYSTEM_INST_PATH.read_text(encoding="utf-8").strip()

    if fig_names:
        fig_list_text = "\n".join(f"- {name}" for name in fig_names)
        fig_instruction = (
            f"本次「可用圖檔清單」（請嚴格使用以下完全一致的檔名填入 \\figright、\\figbelow、\\figcap 或 \\opimg，不要加 figs/ 前綴）：\n"
            f"{fig_list_text}"
        )
    else:
        fig_instruction = (
            "本次「可用圖檔清單」為空（無已提取附圖）。若原卷有附圖，請勿自行編造檔名或輸出 \\figright、\\figbelow、\\figcap、\\opimg 或 \\includegraphics，"
            "改在該題後方加上註解 `% 缺圖：題號說明`。"
        )
    
    user_prompt = (
        "請依照系統指令的所有 LaTeX 排版規範，將以下考卷完整重製為純題目 LaTeX 內容。\n"
        "再次提醒：完全不要輸出任何答案、詳解、解析、\\ansis 或 ansblock；"
        "也不要輸出 \\documentclass、\\begin{document}、\\end{document} 或 markdown 程式碼框。\n\n"
        f"{fig_instruction}"
    )

    parts: list[dict] = [{"text": user_prompt}]
    for idx, (page_path, page_mime) in enumerate(pages, 1):
        parts.append({"text": f"--- 第 {idx} 頁 ---"})
        parts.append(
            {
                "inline_data": {
                    "mime_type": page_mime,
                    "data": base64.b64encode(page_path.read_bytes()).decode("utf-8"),
                }
            }
        )

    print(f"2. 呼叫 Gemini 轉檔（模型順序：{models}）…")
    t0 = time.time()
    raw_tex, used_model = call_gemini_with_retry(api_key, models, sys_inst, parts)
    elapsed = round(time.time() - t0, 1)
    print(f"Gemini ({used_model}) 完成，耗時 {elapsed} 秒。")

    body_code, used_figs, missing_figs, warnings = sanitize_and_validate_body(raw_tex, fig_names)

    safe_stem, date_source = build_output_stem(exam_name, exam_file)
    tex_path = OUTPUT_DIR / f"{safe_stem}.tex"
    full_tex = f"{preamble}\n\n{body_code}\n\n\\end{{document}}\n"
    tex_path.write_text(full_tex, encoding="utf-8")

    report_lines = [
        f"考卷名稱：{exam_name}",
        f"對應原檔：{exam_file['name']}",
        f"檔名日期來源：{date_source}",
        f"頁面數量：{len(pages)}",
        f"使用模型：{used_model}（耗時 {elapsed} 秒）",
        f"可用附圖：{len(fig_names)} 張 {fig_names}",
        f"已引用圖：{len(used_figs)} 張 {used_figs}",
        f"缺失圖檔：{len(missing_figs)} 張 {missing_figs}",
        f"輸出檔案：{tex_path}",
    ]
    if warnings:
        report_lines.append("警告事項：")
        report_lines.extend(f"- {w}" for w in warnings)
    else:
        report_lines.append("警告事項：無")

    report_text = "\n".join(report_lines) + "\n"
    (OUTPUT_DIR / "build_report.txt").write_text(report_text, encoding="utf-8")

    print("\n=== 轉檔檢查報告 ===")
    print(report_text)

    write_github_output(
        {
            "exam_name": exam_name,
            "safe_stem": safe_stem,
            "tex_path": str(tex_path),
            "fig_count": str(len(fig_names)),
            "missing_count": str(len(missing_figs)),
        }
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[錯誤] {exc}", file=sys.stderr)
        sys.exit(1)
