import io
import os
import re
import time
import json
from datetime import datetime, timezone, timedelta
from typing import List, Optional

import fitz  # PyMuPDF
import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaIoBaseUpload

# ===== 環境變數 =====
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
GOOGLE_CLIENT_ID = os.environ["GOOGLE_CLIENT_ID"]
GOOGLE_CLIENT_SECRET = os.environ["GOOGLE_CLIENT_SECRET"]
GOOGLE_REFRESH_TOKEN = os.environ["GOOGLE_REFRESH_TOKEN"]
SPREADSHEET_ID = os.environ["SPREADSHEET_ID"]
FOLDER_ID_INPUT = os.environ["FOLDER_ID_INPUT"]
FOLDER_ID_OUTPUT = os.environ["FOLDER_ID_OUTPUT"]
FOLDER_ID_PROCESSED = os.environ["FOLDER_ID_PROCESSED"]
FOLDER_ID_MANUAL = os.environ["FOLDER_ID_MANUAL"]

GITHUB_RUN_URL = ""
if os.environ.get("GITHUB_SERVER_URL") and os.environ.get("GITHUB_REPOSITORY") and os.environ.get("GITHUB_RUN_ID"):
    GITHUB_RUN_URL = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"

TW_TZ = timezone(timedelta(hours=8))
GEMINI_MODEL = "gemini-3.5-flash-lite"
COARSE_PADDING_RATIO = 0.05  # 第一階段粗框外擴 5%（確保圖形與座標軸絕不被切斷）
FINE_PADDING_RATIO = 0.03    # 第二階段局部精修多留 3%（防截斷，後續交由 OpenCV 精準修邊）




# ===== Gemini Structured Output Schema =====
class FigureItem(BaseModel):
    section_num: Optional[str] = Field(default="", description="大題題號的阿拉伯數字，例如：1、2、3（若原卷為一、二、三請轉為 1、2、3；無大題編號請留空）")
    section: str = Field(description="大題名稱簡稱，例如：單選、多選、選填、填充、計算、混合。若無法判斷請填「未分類」")
    question_num: str = Field(description="題號數字，例如：1、2、12。若為大題共用題組圖可填題組範圍如 1-3")
    sub_question: Optional[str] = Field(default="", description="小題編號，例如 1、2 或 a、b；若無小題請留空字串")
    option: Optional[str] = Field(default="", description="若此圖為選項附圖，填入選項編號（如 1、2 或 A、B，不含括號）；若為題幹附圖請留空字串")
    box_2d: List[int] = Field(description="圖片邊界框座標 [ymin, xmin, ymax, xmax]，範圍 0 到 1000")


class PageAnalysis(BaseModel):
    last_section_num: Optional[str] = Field(default="", description="本頁最後出現的大題題號（阿拉伯數字，供下一頁延續上下文）")
    last_section: str = Field(description="本頁最後出現的大題名稱簡稱（供下一頁延續上下文）")
    figures: List[FigureItem] = Field(default_factory=list, description="本頁偵測到的所有題目附圖清單")

class RefinedBox(BaseModel):
    box_2d: List[int] = Field(description="緊貼純圖形與所有頂點字母、座標軸的精準邊界框 [ymin, xmin, ymax, xmax]，範圍 0 到 1000")

def now_str() -> str:
    return datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S")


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
    drive = build("drive", "v3", credentials=creds)
    sheets = build("sheets", "v4", credentials=creds)
    return drive, sheets


def sanitize_name(text: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "", str(text or "")).strip()


def normalize_section(text: str) -> str:
    s = sanitize_name(text)
    mapping = {
        "單一選擇": "單選",
        "單選題": "單選",
        "多重選擇": "多選",
        "多選題": "多選",
        "選填題": "選填",
        "填充題": "填充",
        "計算題": "計算",
        "混合題": "混合",
    }
    return mapping.get(s, s) or "未分類"


def format_qnum(qnum: str) -> str:
    clean = sanitize_name(qnum)
    return clean.zfill(2) if clean.isdigit() else (clean or "00")


def download_file(drive, file_id: str) -> bytes:
    request = drive.files().get_media(fileId=file_id)
    buf = io.BytesIO()
    downloader = MediaIoBaseDownload(buf, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    return buf.getvalue()


def create_drive_folder(drive, name: str, parent_id: str):
    metadata = {
        "name": name,
        "mimeType": "application/vnd.google-apps.folder",
        "parents": [parent_id],
    }
    folder = drive.files().create(body=metadata, fields="id, webViewLink").execute()
    return folder["id"], folder.get("webViewLink", "")


def upload_png(drive, img: Image.Image, filename: str, parent_id: str) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    media = MediaIoBaseUpload(buf, mimetype="image/png", resumable=True)
    metadata = {"name": filename, "parents": [parent_id]}
    uploaded = drive.files().create(body=metadata, media_body=media, fields="id, webViewLink").execute()
    return uploaded.get("webViewLink", "")


def move_file(drive, file_id: str, target_folder_id: str):
    file_info = drive.files().get(fileId=file_id, fields="parents").execute()
    prev_parents = ",".join(file_info.get("parents", []))
    drive.files().update(
        fileId=file_id,
        addParents=target_folder_id,
        removeParents=prev_parents,
        fields="id, parents",
    ).execute()


def render_pages(file_bytes: bytes, mime_type: str, filename: str) -> List[Image.Image]:
    if mime_type == "application/pdf" or filename.lower().endswith(".pdf"):
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        images = []
        for page in doc:
            pix = page.get_pixmap(dpi=250)
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            images.append(img)
        doc.close()
        return images
    else:
        return [Image.open(io.BytesIO(file_bytes)).convert("RGB")]


def filter_contained_figures(
    figures: List[FigureItem], threshold: float = 0.70
) -> List[FigureItem]:
    """過濾掉被其他較大圖框包住超過 70% 面積的重複誤判小框"""
    kept = []
    for i, f1 in enumerate(figures):
        if len(f1.box_2d) != 4:
            continue
        y1_min, x1_min, y1_max, x1_max = f1.box_2d
        area1 = max(0, y1_max - y1_min) * max(0, x1_max - x1_min)
        if area1 <= 0:
            continue

        is_contained = False
        for j, f2 in enumerate(figures):
            if i == j or len(f2.box_2d) != 4:
                continue
            y2_min, x2_min, y2_max, x2_max = f2.box_2d
            area2 = max(0, y2_max - y2_min) * max(0, x2_max - x2_min)
            if area2 <= area1:
                continue

            inter_w = max(0, min(x1_max, x2_max) - max(x1_min, x2_min))
            inter_h = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
            if (inter_w * inter_h) / area1 >= threshold:
                is_contained = True
                break

        if not is_contained:
            kept.append(f1)
    return kept


def call_gemini_with_retry(
    client: genai.Client, contents: list, schema, backoffs=(5, 15, 30, 60)
):
    last_err = None
    for attempt in range(len(backoffs) + 1):
        try:
            return client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
        except Exception as exc:
            last_err = exc
            err_text = str(exc)
            retryable = any(
                code in err_text
                for code in (
                    "429", "500", "502", "503", "504",
                    "UNAVAILABLE", "RESOURCE_EXHAUSTED", "timeout", "Timeout",
                )
            )
            if retryable and attempt < len(backoffs):
                wait_s = backoffs[attempt]
                print(f"    [重試] Gemini 暫時性錯誤：{err_text[:100]}，等待 {wait_s} 秒…")
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError(f"Gemini 呼叫失敗：{last_err}")


def analyze_page_with_gemini(
    client: genai.Client, img: Image.Image, prev_section_num: str, prev_section: str
) -> PageAnalysis:
    prompt = f"""你是專業的台灣高中考卷圖片擷取助手。請檢視這張考卷頁面，找出所有「題幹附圖」與「選項附圖」（包含幾何圖形、函數圖形、統計圖表、示意圖、表格圖等）。

規則：
1. 【選項附圖拆開框選】：如果題目的選項本身是圖形（例如 (1)~(5) 或 (A)~(E) 各有一張圖），必須將「每一個選項」各自獨立框選成一筆資料，並在 option 欄位填入該選項編號（如 1、2 或 A、B，不含括號），絕對不可把多個選項框在同一張圖裡。若是題幹附圖，option 請留空字串。
2. 【嚴格排除雜訊】：只框選純圖形與其附屬標記（頂點字母如 A, B, C、座標如 (4,0)、角度符號、座標軸箭頭），嚴格排除選項編號（如 (1)~(5)、(A)~(E)）、圖形上方或下方的題幹說明文字、備註（如「註：...」）、水平分隔線、頁首頁尾、浮水印與空白作答格。
3. 【座標格式】：box_2d 為 [ymin, xmin, ymax, xmax]（0~1000 正規化座標），邊界請緊貼圖形與頂點字母。
4. 【大題延續】：上一頁最後的大題為「第 {prev_section_num or '無'} 大題：{prev_section}」。若本頁開頭沒有新的大題標題，請沿用此大題題號與名稱；大題題號請統一轉成阿拉伯數字（例如「一、單選題」→ section_num="1", section="單選"）。
5. 【無圖處理】：若本頁完全沒有任何題幹或選項附圖，figures 請回傳空陣列 []。
"""
    response = call_gemini_with_retry(client, [img, prompt], PageAnalysis)
    return PageAnalysis.model_validate_json(response.text)


def crop_with_padding(
    img: Image.Image, box_2d: List[int], padding_ratio: float
) -> Optional[Image.Image]:
    if len(box_2d) != 4:
        return None
    ymin, xmin, ymax, xmax = box_2d
    if ymin >= ymax or xmin >= xmax:
        return None

    w, h = img.size
    pad_x = int(w * padding_ratio)
    pad_y = int(h * padding_ratio)

    left = max(0, int(xmin / 1000 * w) - pad_x)
    top = max(0, int(ymin / 1000 * h) - pad_y)
    right = min(w, int(xmax / 1000 * w) + pad_x)
    bottom = min(h, int(ymax / 1000 * h) + pad_y)

    if right - left < 10 or bottom - top < 10:
        return None
    return img.crop((left, top, right, bottom))


def expand_if_touching_ink(
    page_img: Image.Image, rect: tuple, max_expand: int = 150
) -> tuple:
    """檢查裁切框四邊是否壓到黑線；若有，在原頁上往外延伸直到遇到乾淨白帶"""
    W, H = page_img.size
    left, top, right, bottom = rect

    px0 = max(0, left - max_expand)
    py0 = max(0, top - max_expand)
    px1 = min(W, right + max_expand)
    py1 = min(H, bottom + max_expand)

    patch = np.array(page_img.crop((px0, py0, px1, py1)).convert("L"))
    ink = patch < 215  # True 代表有墨水像素
    ph, pw = ink.shape

    l, t, r, b = left - px0, top - py0, right - px0, bottom - py0
    gap_stop = 14  # 連續 14 像素全白才停（可完整救回箭頭旁的 x、L1 等字母）

    # 右邊碰線 → 往右擴張
    if r < pw and np.any(ink[t:b, max(0, r - 2):r]):
        streak = 0
        while r < pw:
            if np.any(ink[t:b, r]):
                streak = 0
            else:
                streak += 1
                if streak >= gap_stop:
                    break
            r += 1

    # 左邊碰線 → 往左擴張
    if l > 0 and np.any(ink[t:b, l:min(pw, l + 2)]):
        streak = 0
        while l > 0:
            if np.any(ink[t:b, l - 1]):
                streak = 0
            else:
                streak += 1
                if streak >= gap_stop:
                    break
            l -= 1

    # 下邊碰線 → 往下擴張
    if b < ph and np.any(ink[max(0, b - 2):b, l:r]):
        streak = 0
        while b < ph:
            if np.any(ink[b, l:r]):
                streak = 0
            else:
                streak += 1
                if streak >= gap_stop:
                    break
            b += 1

    # 上邊碰線 → 往上微擴（上限較小，避免吃到上方題目文字）
    if t > 0 and np.any(ink[t:min(ph, t + 2), l:r]):
        streak = 0
        top_limit = max(0, t - 45)
        while t > top_limit:
            if np.any(ink[t - 1, l:r]):
                streak = 0
            else:
                streak += 1
                if streak >= gap_stop:
                    break
            t -= 1

    return (px0 + l, py0 + t, px0 + r, py0 + b)


def refine_crop_with_gemini(
    client: genai.Client, page_img: Image.Image, box_2d: List[int], is_option: bool = False
) -> Optional[Image.Image]:
    if len(box_2d) != 4:
        return None, None
    ymin, xmin, ymax, xmax = box_2d
    if ymin >= ymax or xmin >= xmax:
        return None, None

    W, H = page_img.size
    # 選項附圖改用 2% 粗切緩衝，避免把隔壁選項也切進來
    pad_ratio = 0.02 if is_option else COARSE_PADDING_RATIO
    pad_x = int(W * pad_ratio)
    pad_y = int(H * pad_ratio)

    c_left = max(0, int(xmin / 1000 * W) - pad_x)
    c_top = max(0, int(ymin / 1000 * H) - pad_y)
    c_right = min(W, int(xmax / 1000 * W) + pad_x)
    c_bottom = min(H, int(ymax / 1000 * H) + pad_y)
    if c_right - c_left < 10 or c_bottom - c_top < 10:
        return None, None

    coarse_img = page_img.crop((c_left, c_top, c_right, c_bottom))
    cw, ch = coarse_img.size

    prompt = """這是一張從高中數學考卷粗切下來的局部放大圖。
請找出畫面「正中央」單一主要數學圖形的精準邊界框 box_2d [ymin, xmin, ymax, xmax]（範圍 0 到 1000）：
1. 必須完整保留所有圖形線條、座標軸與箭頭、頂點字母（如 A, B, C, O）、座標標記（如 (4,0)）與角度符號。
2. 嚴格切除選項編號（如 (1)~(5)、(A)~(E)）、水平分隔線、題目說明文字、備註文字（如「註：...」）與空白邊界。
3. 若畫面邊緣出現隔壁選項的圖形或殘影，絕對不可框進去，只框選正中央的那一張圖。
"""
    try:
        response = call_gemini_with_retry(client, [coarse_img, prompt], RefinedBox)
        refined = RefinedBox.model_validate_json(response.text)
        rymin, rxmin, rymax, rxmax = refined.box_2d
        if rymin < rymax and rxmin < rxmax:
            f_pad_x = int(cw * FINE_PADDING_RATIO)
            f_pad_y = int(ch * FINE_PADDING_RATIO)
            f_left = c_left + max(0, int(rxmin / 1000 * cw) - f_pad_x)
            f_top = c_top + max(0, int(rymin / 1000 * ch) - f_pad_y)
            f_right = c_left + min(cw, int(rxmax / 1000 * cw) + f_pad_x)
            f_bottom = c_top + min(ch, int(rymax / 1000 * ch) + f_pad_y)

            # 若四邊壓到黑線，自動在原頁上往外延伸救回完整圖形
            exp_rect = expand_if_touching_ink(page_img, (f_left, f_top, f_right, f_bottom))
            return page_img.crop(exp_rect), exp_rect
    except Exception as e:
        print(f"    二次精修失敗，改用粗切圖：{e}")

    return coarse_img, (c_left, c_top, c_right, c_bottom)


def pixel_refine_crop(img: Image.Image, margin_px: int = 12) -> Image.Image:
    # 轉成灰階並二值化（黑線/文字變 255，白底變 0）
    arr = np.array(img.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY_INV)
    h, w = binary.shape
    if h < 20 or w < 20:
        return img

    # 1. 清除極微小的掃描雜點（面積小於 3 像素）
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    clean = np.zeros_like(binary)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= 3:
            clean[labels == i] = 255

    # 2. 移除靠近頂部或底部的水平分隔線／框線（改用連通元件判斷，抗掃描傾斜）
    num_l2, labels2, stats2, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    for i in range(1, num_l2):
        cy = stats2[i, cv2.CC_STAT_TOP]
        cw = stats2[i, cv2.CC_STAT_WIDTH]
        ch = stats2[i, cv2.CC_STAT_HEIGHT]
        if cw > w * 0.55 and ch < h * 0.15 and (cy < h * 0.18 or cy + ch > h * 0.85):
            clean[labels2 == i] = 0

    # 3. 白帶偵測：移除最上方被空白隔開的「寬文字帶」或「貼頂殘留字」，同時保留窄小的頂點字母（如 C、y）
    row_has_ink = np.sum(clean > 0, axis=1) > 2
    bands = []
    in_band = False
    start_y = 0
    for y, has in enumerate(row_has_ink):
        if has and not in_band:
            start_y = y
            in_band = True
        elif not has and in_band:
            bands.append((start_y, y - 1))
            in_band = False
    if in_band:
        bands.append((start_y, h - 1))

    if len(bands) >= 2:
        main_idx = max(range(len(bands)), key=lambda idx: bands[idx][1] - bands[idx][0])
        main_h = bands[main_idx][1] - bands[main_idx][0]
        for idx in range(main_idx):
            b_start, b_end = bands[idx]
            b_h = b_end - b_start
            gap = bands[idx + 1][0] - b_end
            # 計算該水平區塊的實際寬度
            cols = np.where(np.sum(clean[b_start:b_end + 1, :] > 0, axis=0) > 0)[0]
            b_w = (cols[-1] - cols[0]) if len(cols) > 0 else 0
            # 若高度較扁、與主圖有明顯白帶空隙，且屬於「較寬文字行」或「直接貼齊頂部邊緣」，則視為雜訊切除
            if b_h < main_h * 0.25 and gap >= 6 and (b_w > w * 0.35 or b_start <= 2):
                clean[b_start:b_end + 1, :] = 0
    
    # 3.5 左右白帶偵測：移除最左或最右側被明顯空白隔開的「隔壁選項殘影」（如 → x）
    col_has_ink = np.sum(clean > 0, axis=0) > 2
    v_bands = []
    in_v = False
    start_x = 0
    for x_idx, has in enumerate(col_has_ink):
        if has and not in_v:
            start_x = x_idx
            in_v = True
        elif not has and in_v:
            v_bands.append((start_x, x_idx - 1))
            in_v = False
    if in_v:
        v_bands.append((start_x, w - 1))

    if len(v_bands) >= 2:
        main_v_idx = max(range(len(v_bands)), key=lambda idx: v_bands[idx][1] - v_bands[idx][0])
        main_w = v_bands[main_v_idx][1] - v_bands[main_v_idx][0]

        # 檢查左側孤立殘影
        for idx in range(main_v_idx):
            b_start, b_end = v_bands[idx]
            b_w = b_end - b_start
            gap = v_bands[idx + 1][0] - b_end
            if b_w < main_w * 0.25 and gap >= 18 and (b_start <= 6 or gap >= w * 0.08):
                clean[:, b_start:b_end + 1] = 0

        # 檢查右側孤立殘影
        for idx in range(main_v_idx + 1, len(v_bands)):
            b_start, b_end = v_bands[idx]
            b_w = b_end - b_start
            gap = b_start - v_bands[idx - 1][1]
            if b_w < main_w * 0.25 and gap >= 18 and (b_end >= w - 7 or gap >= w * 0.08):
                clean[:, b_start:b_end + 1] = 0

    # 4. 依剩餘有效墨水像素抓出精準外框，四周統一留白 12 像素
    coords = cv2.findNonZero(clean)
    if coords is None:
        return img
    x, y, bw, bh = cv2.boundingRect(coords)

    left = max(0, x - margin_px)
    top = max(0, y - margin_px)
    right = min(w, x + bw + margin_px)
    bottom = min(h, y + bh + margin_px)

    if (right - left) < 20 or (bottom - top) < 20:
        return img
    return img.crop((left, top, right, bottom))


def update_main_row(sheets, row_idx: int, values: list):
    sheets.spreadsheets().values().update(
        spreadsheetId=SPREADSHEET_ID,
        range=f"處理紀錄!D{row_idx}:J{row_idx}",
        valueInputOption="USER_ENTERED",
        body={"values": [values]},
    ).execute()


def append_detail_rows(sheets, rows: list):
    if not rows:
        return
    sheets.spreadsheets().values().append(
        spreadsheetId=SPREADSHEET_ID,
        range="切圖明細!A:I",
        valueInputOption="USER_ENTERED",
        insertDataOption="INSERT_ROWS",
        body={"values": rows},
    ).execute()


def main():
    drive, sheets = get_google_services()
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)

    res = sheets.spreadsheets().values().get(
        spreadsheetId=SPREADSHEET_ID,
        range="處理紀錄!A2:J",
    ).execute()
    rows = res.get("values", [])

    tasks = []
    for idx, row in enumerate(rows, start=2):
        status = row[3].strip() if len(row) > 3 else ""
        file_id = row[2].strip() if len(row) > 2 else ""
        filename = row[1].strip() if len(row) > 1 else ""
        if status in ("排隊中", "重試") and file_id:
            tasks.append((idx, filename, file_id))

    if not tasks:
        print("目前沒有狀態為「排隊中」或「重試」的考卷。")
        return

    for task_i, (row_idx, filename, file_id) in enumerate(tasks):
        if task_i > 0:
            time.sleep(5)
        start_time = time.time()
        print(f"開始處理：{filename} (ID: {file_id})")

        # 標記為處理中並寫入 Actions Log
        log_cell = f'=HYPERLINK("{GITHUB_RUN_URL}", "查看 Log")' if GITHUB_RUN_URL else ""
        update_main_row(sheets, row_idx, ["處理中", "", "", "", "", "", log_cell])

        try:
            meta = drive.files().get(fileId=file_id, fields="name, mimeType").execute()
            real_name = meta["name"]
            mime_type = meta["mimeType"]
            stem_name = os.path.splitext(real_name)[0]

            file_bytes = download_file(drive, file_id)
            pages = render_pages(file_bytes, mime_type, real_name)
            total_pages = len(pages)

            prev_section_num = ""
            prev_section = "未分類"
            all_crops = []  # (page_num, fig, cropped_img)
            for p_idx, page_img in enumerate(pages, start=1):
                print(f"  分析第 {p_idx}/{total_pages} 頁...")
                analysis = analyze_page_with_gemini(
                    gemini_client, page_img, prev_section_num, prev_section
                )
                page_results = []
                for fig in filter_contained_figures(analysis.figures):
                    # 大題題號與名稱自動繼承（避免跨頁或題目較遠時漏填）
                    if sanitize_name(fig.section_num):
                        prev_section_num = sanitize_name(fig.section_num)
                    else:
                        fig.section_num = prev_section_num

                    if sanitize_name(fig.section) and fig.section != "未分類":
                        prev_section = normalize_section(fig.section)
                    else:
                        fig.section = prev_section

                    # 第一階段粗切 → 第二階段 AI 精修＋碰邊自動外擴 → OpenCV 像素修邊
                    fine_img, rect = refine_crop_with_gemini(
                        gemini_client, page_img, fig.box_2d, is_option=bool(sanitize_name(fig.option))
                    )
                    if fine_img is not None and rect is not None:
                        final_img = pixel_refine_crop(fine_img, margin_px=12)
                        page_results.append((fig, final_img, rect))
                        time.sleep(1.5)


                # 第二階段完成後，再次過濾被較大圖框包住超過 60% 的誤判殘片
                for i, (fig1, img1, r1) in enumerate(page_results):
                    area1 = max(1, (r1[2] - r1[0]) * (r1[3] - r1[1]))
                    is_dup = False
                    for j, (_, _, r2) in enumerate(page_results):
                        if i == j:
                            continue
                        area2 = max(1, (r2[2] - r2[0]) * (r2[3] - r2[1]))
                        if area2 <= area1:
                            continue
                        inter_w = max(0, min(r1[2], r2[2]) - max(r1[0], r2[0]))
                        inter_h = max(0, min(r1[3], r2[3]) - max(r1[1], r2[1]))
                        if (inter_w * inter_h) / area1 >= 0.60:
                            is_dup = True
                            break
                    if not is_dup:
                        all_crops.append((p_idx, fig1, img1))
                
                if sanitize_name(analysis.last_section_num):
                    prev_section_num = sanitize_name(analysis.last_section_num)
                if sanitize_name(analysis.last_section):
                    prev_section = normalize_section(analysis.last_section)
                if p_idx < total_pages:
                    time.sleep(3)


            elapsed = round(time.time() - start_time, 1)

            if not all_crops:
                move_file(drive, file_id, FOLDER_ID_PROCESSED)
                update_main_row(
                    sheets,
                    row_idx,
                    ["完成", total_pages, 0, "", elapsed, "本卷未偵測到題目附圖", log_cell],
                )
                print(f"完成：{real_name}（無附圖）")
                continue

            # 建立輸出資料夾並上傳圖片
            out_folder_id, out_folder_link = create_drive_folder(drive, stem_name, FOLDER_ID_OUTPUT)
            name_counter = {}
            detail_rows = []

            for p_idx, fig, cropped in all_crops:
                sec_num = sanitize_name(fig.section_num)
                sec = normalize_section(fig.section)
                qnum = format_qnum(fig.question_num)
                sub = sanitize_name(fig.sub_question)
                opt = sanitize_name(fig.option).strip("()（）")

                # 組裝檔名：例如 1單選Q03(2).png、3計算Q02-1.png
                base_key = f"{sec_num}{sec}Q{qnum}"
                if sub:
                    base_key += f"-{sub}"
                if opt:
                    base_key += f"({opt})"

                name_counter[base_key] = name_counter.get(base_key, 0) + 1
                seq = name_counter[base_key]

                out_filename = f"{base_key}.png" if seq == 1 else f"{base_key}_{seq}.png"
                img_link = upload_png(drive, cropped, out_filename, out_folder_id)

                sub_display = f"{sub}({opt})" if (sub and opt) else (f"({opt})" if opt else sub)
                detail_rows.append([
                    now_str(),
                    real_name,
                    p_idx,
                    f"{sec_num}{sec}",
                    f"Q{qnum}",
                    sub_display,
                    out_filename,
                    json.dumps(fig.box_2d),
                    f'=HYPERLINK("{img_link}", "開啟圖片")' if img_link else "",
                ])

            append_detail_rows(sheets, detail_rows)
            move_file(drive, file_id, FOLDER_ID_PROCESSED)

            folder_cell = f'=HYPERLINK("{out_folder_link}", "開啟資料夾")' if out_folder_link else ""
            update_main_row(
                sheets,
                row_idx,
                ["完成", total_pages, len(detail_rows), folder_cell, elapsed, "", log_cell],
            )
            print(f"完成：{real_name}，共擷取 {len(detail_rows)} 張圖片。")

        except Exception as e:
            elapsed = round(time.time() - start_time, 1)
            err_msg = str(e)[:300]
            print(f"處理失敗：{filename} -> {err_msg}")
            try:
                move_file(drive, file_id, FOLDER_ID_MANUAL)
            except Exception:
                pass
            update_main_row(
                sheets,
                row_idx,
                ["失敗", "", "", "", elapsed, err_msg, log_cell],
            )


if __name__ == "__main__":
    main()
