import io
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import fitz  # PyMuPDF
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

# ===== 環境變數（沿用既有 Secrets ＋ DRIVE_ROOT_FOLDER_ID） =====
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()
GOOGLE_CLIENT_ID = os.environ["GOOGLE_CLIENT_ID"].strip()
GOOGLE_CLIENT_SECRET = os.environ["GOOGLE_CLIENT_SECRET"].strip()
GOOGLE_REFRESH_TOKEN = os.environ["GOOGLE_REFRESH_TOKEN"].strip()
SPREADSHEET_ID = os.environ["SPREADSHEET_ID"].strip()
DRIVE_ROOT_FOLDER_ID = os.environ["DRIVE_ROOT_FOLDER_ID"].strip()

# ===== 執行參數 =====
SHEET_TAB_NAME = os.environ.get("SHEET_TAB_NAME", "對外重製任務").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
DRY_RUN = os.environ.get("DRY_RUN", "true").lower() == "true"
BATCH_LIMIT = int(os.environ.get("BATCH_LIMIT", "20") or "20")
REQUIRE_SCHOOL_NAME = os.environ.get("REQUIRE_SCHOOL_NAME", "true").lower() == "true"

STATION_001_NAME = "001_檔名規格化"
SUBFOLDER_DUPLICATE = "90_重複原檔"
SUBFOLDER_MANUAL = "99_待人工確認"

TARGET_STATUS = "待處理"
ALREADY_PROCESSED_STATUSES = {
    "已規格化",
    "待人工確認",
    "處理中",
    "完成",
    "已寄送",
}
REQUIRED_EXTRA_HEADERS = ["規格化檔名", "狀態", "答案註記", "辨識摘要", "歸檔位置", "錯誤訊息", "原頁數"]

TW_TZ = timezone(timedelta(hours=8))
CUT_QUEUE_TAB_NAME = os.environ.get("CUT_QUEUE_TAB_NAME", "處理紀錄").strip()


# ===== Gemini Structured Output Schema =====
class ExamMeta(BaseModel):
    academic_year: Optional[str] = Field(
        default="", description="民國學年度數字，例如 114、109；看不出來填空字串"
    )
    semester: Optional[str] = Field(
        default="", description="學期數字：1（上學期）或 2（下學期）；看不出來填空字串"
    )
    exam_type: Optional[str] = Field(
        default="",
        description="統一寫成：第1次段考、第2次段考、第3次段考、模擬考、週考、小考",
    )
    grade: Optional[str] = Field(
        default="", description="統一寫成：國1、國2、國3、高1、高2、高3"
    )
    subject: Optional[str] = Field(
        default="",
        description="數學一律填 數（除非明確標示數A、數B、數甲、數乙才填 數A、數B、數甲、數乙）；其他科目如 國文、英文、物理、化學、生物、地科、歷史、地理、公民、自然、社會",
    )
    school_raw: Optional[str] = Field(
        default="",
        description="逐字照抄考卷抬頭上印的完整校名（例如 臺北市立第一女子高級中學）；卷面無校名填空字串",
    )
    school: Optional[str] = Field(
        default="",
        description="依據 school_raw 轉成學校常用簡稱，例如 新竹高中、建國中學、北一女中、光華國中；卷面無校名填空字串",
    )
    has_answer: bool = Field(
        default=False,
        description="卷面是否含有答案、簡答、詳解或解答內容；純試題為 false",
    )
    confidence: Optional[str] = Field(
        default="medium", description="只能填：high、medium、low"
    )
    needs_second_page: bool = Field(
        default=False,
        description="第 1 頁像是封面、空白、模糊或缺少抬頭（學期/考別/學校/科目）時設為 true",
    )
    note: Optional[str] = Field(
        default="", description="30 字內簡短說明判斷依據或疑慮"
    )


def clean_token(value: Any) -> str:
    s = str(value or "").strip()
    s = re.sub(r'[\\/:*?"<>|\r\n\t\s]+', "", s)
    return s.strip("._")


def md_cell(value: Any) -> str:
    return str(value or "").replace("\r", " ").replace("\n", " ").replace("|", "&#124;").strip()


def normalize_exam_type(raw_exam: Any) -> str:
    s = clean_token(raw_exam)
    if not s:
        return ""
    if any(k in s for k in ("模擬", "週考", "小考", "學測", "分科", "會考")):
        return s
    m = re.search(r"第([123一二三])次", s)
    if m:
        num = {"一": "1", "二": "2", "三": "3"}.get(m.group(1), m.group(1))
        return f"第{num}次段考"
    if any(k in s for k in ("第一次", "1段", "一段")):
        return "第1次段考"
    if any(k in s for k in ("第二次", "2段", "二段")):
        return "第2次段考"
    if any(k in s for k in ("第三次", "3段", "三段", "期末")):
        return "第3次段考"
    if "期中" in s:
        return "第1次段考"
    return s


def normalize_subject(raw_subject: Any) -> str:
    s = clean_token(raw_subject)
    if not s:
        return ""
    s_norm = s.replace("Ａ", "A").replace("Ｂ", "B").replace("ａ", "A").replace("ｂ", "B")
    m = re.search(r"數學?[1-4一二三四()（）]*([AB甲乙])", s_norm, flags=re.IGNORECASE)
    if m:
        return f"數{m.group(1).upper()}"
    if "數學" in s_norm or s_norm == "數":
        return "數"
    return s


def extract_upload_timestamp(
    job_id: str, upload_time_cell: str = "", file_desc: str = ""
) -> str:
    # 1. 最可靠：直接從 Job_ID (EX_YYYYMMDD_HHMMSS_NNN) 擷取
    m = re.match(r"^EX_(\d{8})_(\d{6})(?:_|$)", str(job_id or "").strip())
    if m:
        return f"{m.group(1)}_{m.group(2)}"

    # 2. 次要：從 Drive 檔案說明欄 JSON 讀取 uploadedAt
    raw_desc = str(file_desc or "").strip()
    if raw_desc.startswith("{"):
        try:
            desc_obj = json.loads(raw_desc)
            if isinstance(desc_obj, dict):
                uploaded_at = str(desc_obj.get("uploadedAt") or "").strip()
                if uploaded_at:
                    dt = datetime.fromisoformat(uploaded_at.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=TW_TZ)
                    return dt.astimezone(TW_TZ).strftime("%Y%m%d_%H%M%S")
        except Exception:
            pass

    # 3. 備用：解析試算表「上傳時間」欄（相容 ISO 與 YYYY/MM/DD 上午/下午 HH:MM:SS）
    raw_time = str(upload_time_cell or "").strip()
    if raw_time:
        try:
            dt = datetime.fromisoformat(raw_time.replace("/", "-").replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=TW_TZ)
            return dt.astimezone(TW_TZ).strftime("%Y%m%d_%H%M%S")
        except Exception:
            pass
        m2 = re.match(
            r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})\s*(上午|下午)?\s*(\d{1,2}):(\d{2})(?::(\d{2}))?$",
            raw_time,
        )
        if m2:
            y, mo, d, ampm, h, mi, s = m2.groups()
            hour = int(h)
            if ampm == "上午" and hour == 12:
                hour = 0
            elif ampm == "下午" and hour < 12:
                hour += 12
            return f"{int(y):04d}{int(mo):02d}{int(d):02d}_{hour:02d}{int(mi):02d}{int(s or 0):02d}"

    return ""


# ===== 檔名組裝區（未來想調整命名格式，只改這裡） =====
def build_standardized_filename(
    meta: ExamMeta, job_id: str, upload_ts: str = ""
) -> Tuple[str, bool, List[str]]:
    """
    回傳：(檔名不含版本尾碼, 是否需要人工確認, 缺漏欄位清單)
    預設格式：{上傳日期}_{上傳時間}_{學年度}-{學期}_{考試別}_{年級}{科目}_{學校}.pdf
    """
    year = clean_token(meta.academic_year)
    sem = clean_token(meta.semester)
    exam = normalize_exam_type(meta.exam_type)
    grade = clean_token(meta.grade)
    subject = normalize_subject(meta.subject)
    school = clean_token(meta.school)
    confidence = clean_token(meta.confidence).lower()

    missing: List[str] = []
    if not (year and sem):
        missing.append("學期")
    if not exam:
        missing.append("考別")
    if not grade:
        missing.append("年級")
    if not subject:
        missing.append("科目")
    if REQUIRE_SCHOOL_NAME and not school:
        missing.append("校名")

    needs_manual = len(missing) > 0 or confidence == "low"

    ts_prefix = clean_token(upload_ts) or extract_upload_timestamp(job_id)
    term_part = f"{year}-{sem}" if (year and sem) else (year or "未標學期")
    exam_part = exam or "未標考別"
    grade_subj_part = f"{grade}{subject}" if (grade or subject) else "未標年科"
    school_part = school or "未標校名"

    parts = [ts_prefix, term_part, exam_part, grade_subj_part, school_part]

    if needs_manual:
        tail = job_id.split("_")[-1] if "_" in job_id else job_id[-4:]
        parts.append(clean_token(tail))

    stem = "_".join(p for p in parts if p)
    stem = re.sub(r"_+", "_", stem).strip("._")
    if len(stem) > 90:
        stem = stem[:90].rstrip("._")

    return f"{stem}.pdf", needs_manual, missing


def now_tw_iso() -> str:
    return datetime.now(TW_TZ).isoformat(timespec="seconds")


def now_tw_str() -> str:
    return datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S")


def escape_drive_q(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def col_idx_to_letter(idx_1based: int) -> str:
    res = ""
    n = idx_1based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        res = chr(65 + rem) + res
    return res


def get_google_services():
    creds = Credentials(
        token=None,
        refresh_token=GOOGLE_REFRESH_TOKEN,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=GOOGLE_CLIENT_ID,
        client_secret=GOOGLE_CLIENT_SECRET,
        scopes=[
            "https://www.googleapis.com/auth/drive",
            "https://www.googleapis.com/auth/spreadsheets",
        ],
    )
    creds.refresh(Request())
    drive = build("drive", "v3", credentials=creds, cache_discovery=False)
    sheets = build("sheets", "v4", credentials=creds, cache_discovery=False)
    return drive, sheets


# ===== Google Drive 操作 =====
def get_or_create_folder(
    drive, parent_id: str, name: str, create: bool = True
) -> Optional[str]:
    q = (
        f"mimeType = 'application/vnd.google-apps.folder' "
        f"and name = '{escape_drive_q(name)}' "
        f"and '{escape_drive_q(parent_id)}' in parents "
        f"and trashed = false"
    )
    resp = drive.files().list(
        q=q,
        fields="files(id, name)",
        pageSize=10,
        supportsAllDrives=True,
        includeItemsFromAllDrives=True,
    ).execute()
    files = resp.get("files", [])
    if files:
        return files[0]["id"]
    if not create:
        return None
    created = drive.files().create(
        body={
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [parent_id],
        },
        fields="id",
        supportsAllDrives=True,
    ).execute()
    return created["id"]


def list_file_names_in_folder(drive, folder_id: Optional[str]) -> Set[str]:
    names: Set[str] = set()
    if not folder_id:
        return names
    page_token = None
    while True:
        resp = drive.files().list(
            q=f"'{escape_drive_q(folder_id)}' in parents and trashed = false",
            fields="nextPageToken, files(name)",
            pageSize=100,
            pageToken=page_token,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        ).execute()
        for f in resp.get("files", []):
            if f.get("name"):
                names.add(f["name"])
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return names


def download_drive_file(drive, file_id: str) -> bytes:
    buf = io.BytesIO()
    req = drive.files().get_media(fileId=file_id, supportsAllDrives=True)
    downloader = MediaIoBaseDownload(buf, req)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    return buf.getvalue()


def resolve_unique_name(desired_name: str, existing_names: Set[str]) -> Tuple[str, bool]:
    if desired_name not in existing_names:
        return desired_name, False
    stem, ext = os.path.splitext(desired_name)
    idx = 2
    while True:
        candidate = f"{stem}_v{idx}{ext}"
        if candidate not in existing_names:
            return candidate, True
        idx += 1


def move_rename_and_update_desc(
    drive,
    file_meta: Dict[str, Any],
    target_folder_id: str,
    new_name: str,
    norm_info: Dict[str, Any],
) -> None:
    file_id = file_meta["id"]
    current_parents = file_meta.get("parents", [])
    raw_desc = (file_meta.get("description") or "").strip()

    try:
        desc_obj = json.loads(raw_desc) if raw_desc.startswith("{") else {}
        if not isinstance(desc_obj, dict):
            desc_obj = {"originalDescription": raw_desc}
    except Exception:
        desc_obj = {"originalDescription": raw_desc}

    desc_obj["normalization"] = norm_info
    new_desc = json.dumps(desc_obj, ensure_ascii=False, separators=(",", ":"))

    kwargs: Dict[str, Any] = {
        "fileId": file_id,
        "body": {"name": new_name, "description": new_desc},
        "fields": "id, name, parents",
        "supportsAllDrives": True,
    }
    if target_folder_id not in current_parents:
        kwargs["addParents"] = target_folder_id
        if current_parents:
            kwargs["removeParents"] = ",".join(current_parents)
    elif len(current_parents) > 1:
        others = [p for p in current_parents if p != target_folder_id]
        kwargs["removeParents"] = ",".join(others)

    drive.files().update(**kwargs).execute()


# ===== Google Sheets 操作 =====
def read_sheet_all(sheets) -> Tuple[List[str], List[List[str]]]:
    resp = sheets.spreadsheets().values().get(
        spreadsheetId=SPREADSHEET_ID,
        range=f"'{SHEET_TAB_NAME}'!A1:ZZ",
    ).execute()
    rows = resp.get("values", [])
    if not rows:
        raise RuntimeError(f"工作表「{SHEET_TAB_NAME}」是空的")
    headers = [str(h).strip() for h in rows[0]]
    return headers, rows[1:]


def ensure_headers(sheets, headers: List[str], needed: List[str]) -> Dict[str, int]:
    header_map: Dict[str, int] = {}
    for idx, h in enumerate(headers):
        if h and h not in header_map:
            header_map[h] = idx + 1  # 1-based

    missing = [name for name in needed if name not in header_map]
    if missing and not DRY_RUN:
        start_col = len(headers) + 1
        end_col = start_col + len(missing) - 1
        rng = f"'{SHEET_TAB_NAME}'!{col_idx_to_letter(start_col)}1:{col_idx_to_letter(end_col)}1"
        sheets.spreadsheets().values().update(
            spreadsheetId=SPREADSHEET_ID,
            range=rng,
            valueInputOption="RAW",
            body={"values": [missing]},
        ).execute()
        for i, name in enumerate(missing):
            header_map[name] = start_col + i
    elif missing and DRY_RUN:
        print(f"[DRY RUN] 正式執行時會於右側補上欄位：{', '.join(missing)}")
    return header_map


def update_row_cells(
    sheets, header_map: Dict[str, int], row_num: int, updates: Dict[str, Any]
) -> None:
    if DRY_RUN:
        return
    data = []
    for col_name, val in updates.items():
        col_idx = header_map.get(col_name)
        if not col_idx:
            continue
        cell_ref = f"'{SHEET_TAB_NAME}'!{col_idx_to_letter(col_idx)}{row_num}"
        data.append({"range": cell_ref, "values": [[val]]})
    if data:
        sheets.spreadsheets().values().batchUpdate(
            spreadsheetId=SPREADSHEET_ID,
            body={"valueInputOption": "RAW", "data": data},
        ).execute()


def cell_val(row: List[str], header_map: Dict[str, int], col_name: str) -> str:
    idx = header_map.get(col_name)
    if not idx or idx - 1 >= len(row):
        return ""
    return str(row[idx - 1]).strip()


def read_existing_cut_ids(sheets) -> Set[str]:
    ids: Set[str] = set()
    resp = sheets.spreadsheets().values().get(
        spreadsheetId=SPREADSHEET_ID,
        range=f"'{CUT_QUEUE_TAB_NAME}'!C2:C",
    ).execute()
    for row in resp.get("values", []):
        if row and str(row[0]).strip():
            ids.add(str(row[0]).strip())
    return ids


def append_to_cut_queue(
    sheets, file_id: str, filename: str, web_view_link: str = ""
) -> None:
    if DRY_RUN:
        return
    url = web_view_link or f"https://drive.google.com/file/d/{file_id}/view"
    safe_name = str(filename or "").replace('"', '""')
    file_link = f'=HYPERLINK("{url}", "{safe_name}")'
    sheets.spreadsheets().values().append(
        spreadsheetId=SPREADSHEET_ID,
        range=f"'{CUT_QUEUE_TAB_NAME}'!A:J",
        valueInputOption="USER_ENTERED",
        insertDataOption="INSERT_ROWS",
        body={"values": [[now_tw_str(), file_link, file_id, "排隊中", "", "", "", "", "", ""]]},
    ).execute()


# ===== PDF 轉圖與 Gemini 辨識 =====
def render_pdf_pages_pil(
    pdf_bytes: bytes, page_indices: List[int], dpi: int = 220
) -> Tuple[int, List[Image.Image]]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if doc.is_encrypted:
            if not doc.authenticate(""):
                raise RuntimeError("PDF 已加密，無法讀取")
        total = len(doc)
        images: List[Image.Image] = []
        for idx in page_indices:
            if idx < 0 or idx >= total:
                continue
            page = doc[idx]
            rect = page.rect
            max_pt = max(rect.width, rect.height, 1.0)
            scale = min(dpi / 72.0, 2800.0 / max_pt)
            pix = page.get_pixmap(
                matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False
            )
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            images.append(img)
        return total, images
    finally:
        doc.close()


def analyze_exam_header(
    client: genai.Client, images: List[Image.Image], orig_filename: str
) -> ExamMeta:
    prompt = f"""你是台灣國高中段考／模擬考試卷的檔名規格化助手。
請依據附上的考卷頁面影像（共 {len(images)} 頁）判斷考試基本資訊，並嚴格輸出符合 schema 的 JSON。

原檔名參考（可能不準確，或是手機拍攝的預設檔名）：{orig_filename}

判斷原則：
1. 優先以考卷影像上的抬頭文字為準；原檔名僅作輔助參考，若與影像衝突請以影像為準。
2. 切勿憑空猜測或捏造影像與原檔名中都未出現的資訊，看不出來就填空字串 ""。
3. 欄位格式規範：
   - academic_year：民國學年度數字，例如 "114"、"109"。
   - semester：學期數字，"1"（上學期）或 "2"（下學期）。
   - exam_type：統一寫成 "第1次段考"、"第2次段考"、"第3次段考"、"模擬考"、"週考"、"小考"。規則：第一次期中考／一段／第一次定期評量／未標數字的期中考 → "第1次段考"；第二次期中考／二段／第二次定期評量 → "第2次段考"；第三次定期評量／三段／期末考 → "第3次段考"。
   - grade：統一寫成 "國1"、"國2"、"國3"、"高1"、"高2"、"高3"（七/八/九年級分別轉成 國1/國2/國3）。
   - subject：數學科一律填 "數"（只有明確標示數A、數B、數甲、數乙時，才填 "數A"、"數B"、"數甲"、"數乙"）；其他科目如 "國文"、"英文"、"物理"、"化學"、"生物"、"地科"、"歷史"、"地理"、"公民"、"自然"、"社會"。
   - school_raw：務必先仔細逐字照抄考卷抬頭、頁首或浮水印上印的完整校名（例如「臺北市立第一女子高級中學」），不要憑印象猜測或置換成其他學校；卷面無校名填 ""。
   - school：依據 school_raw 轉成學校常用簡稱，例如「國立新竹高級中學」填 "新竹高中"、「臺北市立建國高級中學」填 "建國中學"、「臺北市立第一女子高級中學」填 "北一女中"、「新竹市立光華國民中學」填 "光華國中"。卷面無校名填 ""。
   - has_answer：只要卷面含有答案、簡答、詳解或解答內容就填 true；純粹空白試題填 false。
   - confidence：只能填 "high"、"medium"、"low"。
   - needs_second_page：若第 1 頁像是封面、空白、模糊或缺少抬頭（學期/考別/學校/科目），請設為 true。
   - note：簡短說明判斷依據或疑慮（30 字內）。
"""
    backoffs = [5, 15, 30]
    last_err: Optional[Exception] = None
    for attempt in range(len(backoffs) + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[*images, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ExamMeta,
                ),
            )
            return ExamMeta.model_validate_json(response.text)
        except Exception as exc:
            last_err = exc
            err_text = str(exc)
            retryable = any(
                code in err_text
                for code in ("429", "500", "502", "503", "504", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "timeout", "Timeout")
            )
            if retryable and attempt < len(backoffs):
                wait_s = backoffs[attempt]
                print(f"  [重試] Gemini 暫時性錯誤：{err_text[:120]}，等待 {wait_s} 秒…")
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError(f"Gemini 辨識失敗：{last_err}")


def summarize_result(
    meta: ExamMeta, paper_note: str, missing: List[str], version_bumped: bool, pages_used: int
) -> str:
    bits = [
        f"信心={clean_token(meta.confidence) or '-'}",
        f"讀頁={pages_used}",
    ]
    if paper_note:
        bits.append(paper_note)
    if meta.school_raw and meta.school_raw.strip():
        bits.append(f"抬頭校名={meta.school_raw.strip()}")
    if missing:
        bits.append(f"缺={','.join(missing)}")
    if version_bumped:
        bits.append("撞名已加版本尾碼")
    if meta.note and meta.note.strip():
        bits.append(meta.note.strip())
    return "；".join(bits)


def append_github_summary(results: List[Dict[str, str]]) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    mode_text = "試跑預覽（DRY RUN，未更動檔案與試算表）" if DRY_RUN else "正式執行"
    lines = [
        f"## 001 檔名規格化執行結果 — {mode_text}",
        "",
        "| Job_ID | 原檔名 | 規格化檔名 | 答案註記 | 狀態 | 歸檔位置 | 摘要／訊息 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in results:
        lines.append(
            f"| `{md_cell(r['job_id'])}` | {md_cell(r['orig_name'])} | `{md_cell(r['new_name'])}` | {md_cell(r['answer_note'])} | {md_cell(r['status'])} | {md_cell(r['folder'])} | {md_cell(r['note'])} |"
        )
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    print(f"=== 啟動 001_檔名規格化（DRY_RUN={DRY_RUN}, LIMIT={BATCH_LIMIT}, MODEL={GEMINI_MODEL}）===")
    drive, sheets = get_google_services()
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)

    station_001_id = get_or_create_folder(
        drive, DRIVE_ROOT_FOLDER_ID, STATION_001_NAME, create=not DRY_RUN
    )
    if not station_001_id and DRY_RUN:
        print(f"[DRY RUN] 找不到 {STATION_001_NAME}，正式執行時會自動建立。")
        dup_folder_id = None
        manual_folder_id = None
    else:
        dup_folder_id = get_or_create_folder(
            drive, station_001_id, SUBFOLDER_DUPLICATE, create=not DRY_RUN
        )
        manual_folder_id = get_or_create_folder(
            drive, station_001_id, SUBFOLDER_MANUAL, create=not DRY_RUN
        )

    existing_ok_names = list_file_names_in_folder(drive, station_001_id)
    existing_manual_names = list_file_names_in_folder(drive, manual_folder_id)

    headers, data_rows = read_sheet_all(sheets)
    header_map = ensure_headers(sheets, headers, REQUIRED_EXTRA_HEADERS)

    seen_md5: Dict[str, Dict[str, str]] = {}
    pending_items: List[Tuple[int, List[str]]] = []

    for i, row in enumerate(data_rows):
        row_num = i + 2
        status = cell_val(row, header_map, "狀態")
        md5 = cell_val(row, header_map, "原檔MD5").lower()
        if md5 and status in ALREADY_PROCESSED_STATUSES:
            seen_md5[md5] = {
                "job_id": cell_val(row, header_map, "Job_ID"),
                "std_name": cell_val(row, header_map, "規格化檔名"),
            }
        if status == TARGET_STATUS:
            pending_items.append((row_num, row))

    print(f"找到 {len(pending_items)} 筆「{TARGET_STATUS}」任務。")
    if not pending_items:
        append_github_summary([])
        return 0

    targets = pending_items[:BATCH_LIMIT]
    existing_cut_ids = read_existing_cut_ids(sheets)
    summary_rows: List[Dict[str, str]] = []
    fail_count = 0

    for idx, (row_num, row) in enumerate(targets, start=1):
        job_id = cell_val(row, header_map, "Job_ID") or f"ROW_{row_num}"
        orig_name = cell_val(row, header_map, "原檔名")
        file_id = cell_val(row, header_map, "原檔Drive_ID")
        orig_pages_str = cell_val(row, header_map, "原頁數")
        md5 = cell_val(row, header_map, "原檔MD5").lower()
        upload_time_str = cell_val(row, header_map, "上傳時間")

        print(f"\n[{idx}/{len(targets)}] 處理 {job_id}（{orig_name}）")
        if not file_id:
            fail_count += 1
            msg = "缺少 原檔Drive_ID"
            update_row_cells(sheets, header_map, row_num, {"狀態": "規格化失敗", "錯誤訊息": msg})
            summary_rows.append({
                "job_id": job_id, "orig_name": orig_name, "new_name": "", "answer_note": "",
                "status": "規格化失敗", "folder": "-", "note": msg,
            })
            continue

        try:
            file_meta = drive.files().get(
                fileId=file_id,
                fields="id, name, parents, description, md5Checksum, webViewLink",
                supportsAllDrives=True,
            ).execute()
            actual_md5 = md5 or str(file_meta.get("md5Checksum", "")).lower()
            upload_ts = extract_upload_timestamp(
                job_id,
                upload_time_cell=upload_time_str,
                file_desc=file_meta.get("description", ""),
            )

            # 跨人 MD5 去重
            if actual_md5 and actual_md5 in seen_md5:
                ref = seen_md5[actual_md5]
                dup_name = f"{job_id}_DUP_{ref['std_name'] or orig_name}"
                if not dup_name.lower().endswith(".pdf"):
                    dup_name += ".pdf"
                if not DRY_RUN:
                    norm_info = {
                        "normalizedAt": now_tw_iso(),
                        "status": "重複_同MD5",
                        "duplicateOfJobId": ref["job_id"],
                        "normalizedName": ref["std_name"],
                        "archiveFolder": f"{STATION_001_NAME}/{SUBFOLDER_DUPLICATE}",
                    }
                    move_rename_and_update_desc(drive, file_meta, dup_folder_id, dup_name, norm_info)
                    update_row_cells(sheets, header_map, row_num, {
                        "規格化檔名": ref["std_name"],
                        "狀態": "重複_同MD5",
                        "辨識摘要": f"與 {ref['job_id']} 檔案完全相同",
                        "歸檔位置": f"{STATION_001_NAME}/{SUBFOLDER_DUPLICATE}",
                        "錯誤訊息": "",
                    })
                print(f"  → 重複檔案（同 {ref['job_id']}），歸檔至 {SUBFOLDER_DUPLICATE}")
                summary_rows.append({
                    "job_id": job_id, "orig_name": orig_name, "new_name": ref["std_name"],
                    "answer_note": "", "status": "重複_同MD5",
                    "folder": SUBFOLDER_DUPLICATE, "note": f"同 {ref['job_id']}",
                })
                continue

            # 下載 PDF 並轉出第 1 頁辨識
            pdf_bytes = download_drive_file(drive, file_id)
            total_pages, imgs_p1 = render_pdf_pages_pil(pdf_bytes, [0], dpi=220)
            if not imgs_p1:
                raise RuntimeError("PDF 無有效頁面")

            meta = analyze_exam_header(gemini_client, imgs_p1, orig_name)
            pages_used = 1

            # 若第 1 頁資訊不足且有第 2 頁，補送第 1～2 頁重新辨識
            _, draft_manual, _ = build_standardized_filename(meta, job_id, upload_ts)
            if total_pages >= 2 and (meta.needs_second_page or draft_manual):
                print("  → 第 1 頁資訊不足，補送第 1～2 頁重新辨識…")
                _, imgs_p12 = render_pdf_pages_pil(pdf_bytes, [0, 1], dpi=180)
                meta = analyze_exam_header(gemini_client, imgs_p12, orig_name)
                pages_used = 2

            meta.exam_type = normalize_exam_type(meta.exam_type)
            meta.subject = normalize_subject(meta.subject)
            paper_note = "附答案" if meta.has_answer else ""

            base_name, needs_manual, missing = build_standardized_filename(meta, job_id, upload_ts)


            if needs_manual:
                target_folder_id = manual_folder_id
                folder_label = f"{STATION_001_NAME}/{SUBFOLDER_MANUAL}"
                final_name, bumped = resolve_unique_name(base_name, existing_manual_names)
                existing_manual_names.add(final_name)
                status_text = "待人工確認"
            else:
                target_folder_id = station_001_id
                folder_label = STATION_001_NAME
                final_name, bumped = resolve_unique_name(base_name, existing_ok_names)
                existing_ok_names.add(final_name)
                status_text = "已規格化"

            summary_note = summarize_result(meta, paper_note, missing, bumped, pages_used)

            if not DRY_RUN:
                norm_info = {
                    "normalizedAt": now_tw_iso(),
                    "status": status_text,
                    "normalizedName": final_name,
                    "answerNote": paper_note,
                    "archiveFolder": folder_label,
                    "versionedFrom": base_name if bumped else "",
                    "pagesUsedForOCR": pages_used,
                    "extracted": meta.model_dump(),
                }
                move_rename_and_update_desc(drive, file_meta, target_folder_id, final_name, norm_info)

                sheet_updates: Dict[str, Any] = {
                    "規格化檔名": final_name,
                    "狀態": status_text,
                    "答案註記": paper_note,
                    "辨識摘要": summary_note,
                    "歸檔位置": folder_label,
                    "錯誤訊息": "",
                }
                if not orig_pages_str:
                    sheet_updates["原頁數"] = total_pages
                update_row_cells(sheets, header_map, row_num, sheet_updates)
                if status_text == "已規格化" and file_id not in existing_cut_ids:
                    try:
                        append_to_cut_queue(
                            sheets, file_id, final_name, file_meta.get("webViewLink", "")
                        )
                        existing_cut_ids.add(file_id)
                    except Exception as q_exc:
                        print(f"  [提醒] 寫入切圖佇列失敗（稍後補掃即可）：{q_exc}")

            if actual_md5:
                seen_md5[actual_md5] = {"job_id": job_id, "std_name": final_name}

            tag = f"{paper_note}｜{folder_label}" if paper_note else folder_label
            print(f"  → {status_text}：{final_name}（{tag}）｜{summary_note}")
            summary_rows.append({
                "job_id": job_id, "orig_name": orig_name, "new_name": final_name,
                "answer_note": paper_note, "status": status_text,
                "folder": folder_label, "note": summary_note,
            })

            time.sleep(2)

        except HttpError as exc:
            fail_count += 1
            msg = f"Google API 錯誤：{exc.reason if hasattr(exc, 'reason') else exc}"
            print(f"  [失敗] {msg}")
            update_row_cells(sheets, header_map, row_num, {"狀態": "規格化失敗", "錯誤訊息": msg[:300]})
            summary_rows.append({
                "job_id": job_id, "orig_name": orig_name, "new_name": "", "answer_note": "",
                "status": "規格化失敗", "folder": "-", "note": msg[:120],
            })
        except Exception as exc:
            fail_count += 1
            msg = str(exc)
            print(f"  [失敗] {msg}")
            update_row_cells(sheets, header_map, row_num, {"狀態": "規格化失敗", "錯誤訊息": msg[:300]})
            summary_rows.append({
                "job_id": job_id, "orig_name": orig_name, "new_name": "", "answer_note": "",
                "status": "規格化失敗", "folder": "-", "note": msg[:120],
            })

    append_github_summary(summary_rows)
    print(f"\n=== 結束：共處理 {len(targets)} 筆，失敗 {fail_count} 筆 ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
