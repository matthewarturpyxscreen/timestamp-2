
# ============================================================
# TIMESTAMP GENERATOR V9.1 - STREAMLIT UI (FULL AUTO TIMEZONE + ADJUSTABLE BOLD + BATCH OCR)
# ============================================================
#
# FONT:
# AVHershey Simplex Medium
#
# SOURCE:
# https://github.com/yangcht/Hershey_font_TTF
#
# Port dari versi Google Colab (V7.4 New Input freetext +
# Gemini OCR). Fungsi inti (normalisasi teks, parsing
# timestamp, render font, OCR Gemini) TIDAK diubah logikanya
# -- hanya lapisan UI/IO yang disempurnakan tampilannya.
#
# V7.5 (baru):
# - AUTO-FIT font: baris teks yang kepanjangan (misal nama
#   lokasi panjang) otomatis mengecilkan ukuran font supaya
#   TIDAK kepotong di tepi kanan foto. Ukuran font tetap sama
#   rata untuk ketiga baris (bukan per-baris beda ukuran).
#
# Credit:
# Matthew Artur Panahatan Sitorus
# Nikita Adriella Virginia Jacob
# ============================================================


# ============================================================
# IMPORT
# ============================================================

import os
import inspect
import re
import io
import glob
import hashlib
import secrets
import subprocess
from html import escape as _pyx_html_escape

import cv2
import numpy as np
import streamlit as st

from PIL import (
    Image,
    ImageDraw,
    ImageFont,
    ImageOps
)

from google import genai
from google.genai import types as genai_types

try:
    from streamlit_paste_button import paste_image_button as pbutton
except (ImportError, KeyError):
    # Paste komponen tambahan; upload screenshot tetap berfungsi.
    pbutton = None

from pyx_geotag_templates import (
    TEMPLATE_CLASSIC, TEMPLATE_CAMERA_GPS, TEMPLATE_OPTIONS,
)
from workspace_preview import compact_preview, input_signature, output_is_stale, single_preview, cached_single_photo
from pyx_image_job_guard import image_job_slot
# Presentation aliases: legacy renderer/parser/OCR function bodies are untouched.
from pyx_ocr_layout_bridge import (
    coordinate_anywhere as coordinate_from_ocr,
    coordinate_anywhere as first_nonempty_line,
    normalize_layout_ocr as normalize_ocr_lines,
    replace_coordinate_line as replace_first_line,
    screenshot_fingerprint,
)


# ============================================================
# ============================================================
# CONFIGURATION (SAMA PERSIS DENGAN VERSI COLAB)
# ============================================================
# ============================================================


# ============================================================
# MASTER WIDTH
# ============================================================

REFERENCE_WIDTH = 2048


# ============================================================
# FONT SIZE
# ============================================================

REFERENCE_FONT_SIZE = 70

# Ukuran timestamp dinyatakan sebagai % dari lebar foto, supaya
# otomatis mengikuti resolusi/rasio foto apapun yang diupload.
# Diatur langsung di sini oleh program (bukan lewat UI) --
# tinggal ganti angka ini kalau mau lebih besar/kecil lagi.
DEFAULT_FONT_SIZE_PERCENT = 5.0

# --------------------------------------------------------
# Batas bawah font size (px) saat auto-fit mengecilkan teks.
# Ini jaring pengaman supaya teks tidak jadi mikroskopis kalau
# baris lokasinya sangat-sangat panjang -- kalau sudah mentok
# batas ini, teks dibiarkan sedikit mepet ke tepi daripada
# jadi tidak terbaca sama sekali.
# --------------------------------------------------------

MIN_FONT_SIZE_PX = 14


# ============================================================
# TEXT COLOR
# ============================================================

TEXT_COLOR = (
    255,
    255,
    255
)


# ============================================================
# OUTLINE
# ============================================================

REFERENCE_OUTLINE_WIDTH = 2


OUTLINE_COLOR = (
    0,
    0,
    0
)


# ============================================================
# OUTLINE OFFSET
# ============================================================

REFERENCE_OUTLINE_OFFSET_X = 0

REFERENCE_OUTLINE_OFFSET_Y = 0


# ============================================================
# LETTER SPACING
# ============================================================

REFERENCE_LETTER_SPACING = -1


# ============================================================
# SPACE SCALE
# ============================================================

SPACE_SCALE = 0.75


# ============================================================
# POSISI
# ============================================================

REFERENCE_LEFT_MARGIN = 32

REFERENCE_BOTTOM_MARGIN = 88

REFERENCE_LINE_SPACING = 78


# ============================================================
# TEXT ANCHOR
# ============================================================

TEXT_ANCHOR = "ls"


# ============================================================
# ============================================================
# FONT SETUP (DENGAN CACHE STREAMLIT)
# ============================================================
# ============================================================

REPO_DIR = "Hershey_font_TTF"


# ============================================================
# DAFTAR KATA UNTUK NAMA FILE RANDOM
# ============================================================
#
# Dipakai buat bikin nama file download unik & gampang dibaca,
# contoh: FOTO_hangatpelangi.jpg
# ============================================================

RANDOM_WORD_LIST_A = [
    "hangat", "cerah", "biru", "senja", "kilat", "lembut",
    "gemilang", "rindang", "damai", "megah", "riang", "sejuk",
    "terang", "elok", "anggun", "cepat", "tenang", "ceria",
]

RANDOM_WORD_LIST_B = [
    "pelangi", "senja", "camar", "kabut", "elang", "bintang",
    "ombak", "awan", "bukit", "kilau", "embun", "cakrawala",
    "merpati", "fajar", "angin", "karang", "hutan", "samudra",
]


# ============================================================
# FONT PATH - FIX PEMILIHAN FONT REGULER
# ============================================================

@st.cache_resource(show_spinner="Menyiapkan font Hershey...")
def get_font_path():

    if not os.path.exists(REPO_DIR):

        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "https://github.com/yangcht/Hershey_font_TTF.git",
                REPO_DIR
            ],
            check=True
        )

    font_candidates = glob.glob(
        os.path.join(
            REPO_DIR,
            "**",
            "*Simplex*Medium*.ttf"
        ),
        recursive=True
    )

    # Buang font Italic dan Oblique.
    regular_candidates = [
        path
        for path in font_candidates
        if "italic" not in os.path.basename(path).lower()
        and "oblique" not in os.path.basename(path).lower()
    ]

    if not regular_candidates:

        raise Exception(
            "Font AVHershey Simplex Medium reguler tidak ditemukan. "
            "Periksa isi repository Hershey_font_TTF."
        )

    # Prioritaskan nama file AVHershey Simplex Medium reguler.
    def font_priority(path):

        filename = os.path.basename(path).lower()

        normalized_filename = re.sub(
            r"[^a-z0-9]",
            "",
            filename
        )

        return (
            "avhersheysimplexmedium" not in normalized_filename,
            len(path)
        )

    regular_candidates.sort(
        key=font_priority
    )

    selected_font = regular_candidates[0]

    print("FONT AKTIF:", selected_font)

    return selected_font


# ------------------------------------------------------------
# Cache objek font per (path, size) supaya file .ttf tidak
# di-parse ulang dari disk setiap kali generate dipanggil --
# ImageFont.truetype() lumayan mahal kalau dipanggil berulang.
# ------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_font(font_path, font_size):

    return ImageFont.truetype(
        font_path,
        font_size
    )


# ============================================================
# OCR PAKAI GEMINI AI (LOGIKA SAMA DENGAN VERSI COLAB)
# ============================================================

GEMINI_MODEL_NAME = "gemini-flash-lite-latest"


def ocr_extract_text_gemini(
    pil_image,
    api_key
):

    # FIX: KUNCI API KE V1BETA
    # Agar alias gemini-flash-lite-latest tetap bisa digunakan
    # meskipun google-genai sudah versi 3.x.

    client = genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(
            api_version="v1beta"
        )
    )

    print("DEBUG OCR: FUNGSI V1BETA AKTIF")

    # --------------------------------------------------------
    # Convert PIL image ke bytes PNG
    # --------------------------------------------------------

    image_buffer = io.BytesIO()

    pil_image.save(
        image_buffer,
        format="PNG"
    )

    image_bytes = image_buffer.getvalue()

    # --------------------------------------------------------
    # Kirim ke Gemini
    # --------------------------------------------------------

    response = client.models.generate_content(

        model=GEMINI_MODEL_NAME,

        contents=[

            genai_types.Part.from_bytes(
                data=image_bytes,
                mime_type="image/png"
            ),

            GEMINI_OCR_PROMPT
        ]
    )

    raw_text = response.text or ""

    # --------------------------------------------------------
    # Bersihkan kemungkinan markdown code fence
    # --------------------------------------------------------

    raw_text = re.sub(
        r"^```[a-zA-Z]*\n?",
        "",
        raw_text.strip()
    )

    raw_text = re.sub(
        r"```$",
        "",
        raw_text.strip()
    )

    lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip()
    ]

    return "\n".join(lines)


# ============================================================
# LOAD FOTO DENGAN FIX ORIENTASI EXIF
# ============================================================

def load_pil_image_fixed_orientation(uploaded_file):

    pil_image = Image.open(
        uploaded_file
    )

    pil_image = ImageOps.exif_transpose(
        pil_image
    )

    pil_image = pil_image.convert(
        "RGB"
    )

    return pil_image


GEMINI_OCR_PROMPT = """
Tugas kamu adalah TRANSKRIPSI VISUAL persis dari overlay timestamp GPS kamera
pada gambar ini (koordinat, lokasi/alamat, tanggal/jam dan zona waktu).

ATURAN PALING PENTING: PERTAHANKAN PEMISAHAN BARIS SECARA VISUAL.
- SETIAP baris tulisan yang terlihat terpisah secara vertikal pada gambar
  wajib menjadi SATU baris tersendiri pada jawaban, dipisahkan newline (Enter).
- JANGAN PERNAH menggabungkan dua baris alamat menjadi satu kalimat/baris.
- JANGAN memindahkan kata antarbaris, membungkus ulang, atau membuat baris baru
  hanya karena panjang teks. Ikuti posisi Enter sebagaimana TERLIHAT di foto.
- Jika alamat di gambar satu baris, keluarkan satu baris alamat. Jika alamat
  dua baris, keluarkan dua baris alamat; tiga baris, keluarkan tiga baris.
- Pertahankan urutan dari atas ke bawah, koordinat dan tanda baca, jumlah digit,
  spasi antar-kata, serta tanggal/jam/zona waktu seperti yang terbaca.
- Jangan koreksi nama lokasi, jangan mengubah WIB/WITA/WIT, jangan menambah
  atau menebak detail yang tidak tampak. Fokus hanya pada teks overlay.
- HANYA keluarkan teks hasil transkripsi, TANPA label seperti "Baris 1:",
  TANPA markdown/code block, tanda kutip, judul, bullet, atau penjelasan.

Contoh jika gambar memperlihatkan EMPAT baris secara fisik:
-6.5500687, 107.4378152
Desa Sukamaju, Kecamatan Cibatu,
Kabupaten Purwakarta, Jawa Barat
27/10/2026 10:20:23 WIB

Contoh di atas HANYA menunjukkan FORMAT dan posisi baris, BUKAN isi
untuk disalin. Keluarkan SELURUH baris yang benar-benar terlihat pada
GAMBAR AKTUAL, apakah itu 3, 4, 5, atau lebih baris.
""".strip()


def ocr_extract_text_gemini(
    pil_image,
    api_key
):

    client = genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(
            api_version="v1beta"
        )
    )

    image_buffer = io.BytesIO()

    pil_image.save(
        image_buffer,
        format="PNG"
    )

    image_bytes = image_buffer.getvalue()

    response = client.models.generate_content(
        model=GEMINI_MODEL_NAME,
        contents=[
            genai_types.Part.from_bytes(
                data=image_bytes,
                mime_type="image/png"
            ),
            GEMINI_OCR_PROMPT
        ]
    )

    raw_text = response.text or ""

    raw_text = re.sub(
        r"^```[a-zA-Z]*\n?",
        "",
        raw_text.strip()
    )

    raw_text = re.sub(
        r"```$",
        "",
        raw_text.strip()
    )

    lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip()
    ]

    return "\n".join(lines)


# ============================================================
# NORMALISASI TEXT
# ============================================================

def normalize_coordinate(text):

    text = re.sub(
        r"\s+",
        " ",
        text.strip()
    )

    text = re.sub(
        r"\s*,",
        ",",
        text
    )

    text = re.sub(
        r",\s*",
        ",  ",
        text
    )

    return text


def normalize_location(text):

    text = re.sub(
        r"\s+",
        " ",
        text.strip()
    )

    text = re.sub(
        r"\s*,",
        ",",
        text
    )

    text = re.sub(
        r",\s*",
        ",  ",
        text
    )

    return text


def normalize_datetime(text):

    text = re.sub(
        r"\s+",
        " ",
        text.strip()
    )

    time_match = re.search(
        r"\b(\d{1,2}:\d{2}:\d{2})\b",
        text
    )

    if time_match:

        time_value = time_match.group(1)

        before = text[
            :time_match.start()
        ].strip()

        after = text[
            time_match.end():
        ].strip()

        after = re.sub(
            r"^\s*WIB\s*$",
            "WIB",
            after,
            flags=re.IGNORECASE
        )

        if after:

            return (
                before
                + " "
                + time_value
                + "  "
                + after
            )

        else:

            return (
                before
                + " "
                + time_value
            )

    return text


# ============================================================
# PARSE TIMESTAMP
# ============================================================

def parse_timestamp(raw_text):

    lines = raw_text.splitlines()

    lines = [
        line.strip()
        for line in lines
        if line.strip()
    ]

    if len(lines) == 0:

        raise ValueError(
            "Input minimal harus terdiri dari 1 baris."
        )

    normalized_lines = []

    # Koordinat selalu di atas; tanggal/jam diidentifikasi dari pola,
    # bukan diasumsikan selalu baris ketiga. Ini memungkinkan alamat
    # lebih dari satu baris pada Batch Manual / OCR.
    for index, line in enumerate(lines):

        if index == 0:

            normalized_lines.append(
                normalize_coordinate(line)
            )

        elif re.search(
            r"(?<!\d)\d{1,2}[/-]\d{1,2}[/-]\d{4}(?!\d)",
            line
        ):

            normalized_lines.append(
                normalize_datetime(line)
            )

        else:

            normalized_lines.append(
                normalize_location(line)
            )

    return normalized_lines


# ============================================================
# DRAW TIMESTAMP
# ============================================================

def draw_timestamp(
    draw,
    text,
    x,
    baseline,
    font,
    outline_width,
    letter_spacing,
    space_scale,
    outline_offset_x,
    outline_offset_y,
    bold_enabled=False,
    bold_offset_px=1,
):

    current_x = float(x)

    # Lebar spasi sama untuk semua karakter " " di baris yang
    # sama, jadi dihitung sekali saja sebelum loop
    space_width = draw.textlength(
        " ",
        font=font
    ) * space_scale

    for char in text:

        if char == " ":

            current_x += (
                space_width +
                letter_spacing
            )

            continue

        draw_position = (
            round(current_x + outline_offset_x),
            round(baseline + outline_offset_y),
        )

        if bold_enabled:

            # TRUE SYNTHETIC BOLD untuk AVHershey Simplex Medium.
            # Pass 1 membuat outline hitam di luar glyph yang sudah ditebalkan.
            draw.text(
                draw_position,
                char,
                font=font,
                fill=TEXT_COLOR,
                stroke_width=outline_width + bold_offset_px,
                stroke_fill=OUTLINE_COLOR,
                anchor=TEXT_ANCHOR,
            )

            # Pass 2 menebalkan badan huruf dengan stroke putih.
            # Ini jauh lebih terlihat daripada sekadar menggeser glyph 1 px.
            draw.text(
                draw_position,
                char,
                font=font,
                fill=TEXT_COLOR,
                stroke_width=bold_offset_px,
                stroke_fill=TEXT_COLOR,
                anchor=TEXT_ANCHOR,
            )

        else:

            draw.text(
                draw_position,
                char,
                font=font,
                fill=TEXT_COLOR,
                stroke_width=outline_width,
                stroke_fill=OUTLINE_COLOR,
                anchor=TEXT_ANCHOR,
            )

        char_width = draw.textlength(
            char,
            font=font
        )

        current_x += (
            char_width +
            letter_spacing
        )


# ============================================================
# UKUR LEBAR TEKS (BUAT AUTO-FIT)
# ============================================================

def measure_line_width(
    measure_draw,
    text,
    font,
    letter_spacing,
    space_scale
):

    space_width = measure_draw.textlength(
        " ",
        font=font
    ) * space_scale

    total_width = 0.0

    for char in text:

        if char == " ":

            total_width += (
                space_width +
                letter_spacing
            )

        else:

            total_width += (
                measure_draw.textlength(
                    char,
                    font=font
                ) +
                letter_spacing
            )

    return total_width


def wrap_line_to_width(
    measure_draw,
    text,
    font,
    letter_spacing,
    space_scale,
    max_width,
):
    """Wrap teks berdasarkan kata tanpa mengubah ukuran font.

    Dipakai khusus True Uniform Batch Lock supaya semua foto memakai
    ukuran karakter px yang benar-benar sama. Baris panjang di foto
    sempit dibungkus ke baris berikutnya, bukan mengecilkan font.
    """

    text = str(text or "").strip()

    if not text:
        return [""]

    if measure_line_width(
        measure_draw,
        text,
        font,
        letter_spacing,
        space_scale
    ) <= max_width:

        return [text]

    words = text.split()

    if len(words) <= 1:
        return [text]

    wrapped = []
    current = words[0]

    for word in words[1:]:

        candidate = current + " " + word

        if measure_line_width(
            measure_draw,
            candidate,
            font,
            letter_spacing,
            space_scale
        ) <= max_width:

            current = candidate

        else:

            wrapped.append(current)
            current = word

    wrapped.append(current)

    return wrapped


# ============================================================
# GENERATE TIMESTAMP
# ============================================================

def generate_timestamp_image(
    image_cv,
    raw_timestamp_text,
    font_size_percent=DEFAULT_FONT_SIZE_PERCENT,
    font_size_mode="short_edge",
    fixed_font_size_px=80,
    font_size_px_override=None,
    preserve_locked_font_size=False,
    bold_enabled=False,
    bold_strength_percent=25,
):

    lines = parse_timestamp(
        raw_timestamp_text
    )

    height, width = image_cv.shape[:2]

    # --------------------------------------------------------
    # Font size AWAL
    # --------------------------------------------------------

    if font_size_px_override is not None:

        initial_font_size = max(
            1,
            int(round(font_size_px_override))
        )

        sizing_basis = "batch_lock_px"

    elif font_size_mode == "fixed_px":

        initial_font_size = max(
            1,
            int(round(fixed_font_size_px))
        )

        sizing_basis = "fixed_px"

    elif font_size_mode == "width":

        initial_font_size = max(
            1,
            round(width * (font_size_percent / 100))
        )

        sizing_basis = "width_percent"

    else:

        initial_font_size = max(
            1,
            round(min(width, height) * (font_size_percent / 100))
        )

        sizing_basis = "short_edge_percent"

    font_size = initial_font_size

    font_path = get_font_path()

    # --------------------------------------------------------
    # TRUE UNIFORM BATCH LOCK / AUTO-FIT
    # --------------------------------------------------------

    measure_draw = ImageDraw.Draw(
        Image.new("RGB", (1, 1))
    )

    scale_ratio = None
    left_margin = None
    right_margin = None
    letter_spacing = None
    font = None
    wrap_applied = False
    original_line_count = len(lines)

    true_uniform_lock = bool(
        preserve_locked_font_size
        and font_size_px_override is not None
    )

    if true_uniform_lock:

        scale_ratio = font_size / REFERENCE_FONT_SIZE

        left_margin = round(
            REFERENCE_LEFT_MARGIN * scale_ratio
        )

        right_margin = left_margin

        letter_spacing = (
            REFERENCE_LETTER_SPACING * scale_ratio
        )

        font = get_font(
            font_path,
            font_size
        )

        available_width = max(
            1,
            width - left_margin - right_margin
        )

        wrapped_lines = []

        for line in lines:

            wrapped_lines.extend(
                wrap_line_to_width(
                    measure_draw,
                    line,
                    font,
                    letter_spacing,
                    SPACE_SCALE,
                    available_width,
                )
            )

        lines = wrapped_lines

        wrap_applied = (
            len(lines) != original_line_count
        )

        auto_fit_applied = False

    else:

        for _ in range(6):

            scale_ratio = font_size / REFERENCE_FONT_SIZE

            left_margin = round(
                REFERENCE_LEFT_MARGIN * scale_ratio
            )

            right_margin = left_margin

            letter_spacing = (
                REFERENCE_LETTER_SPACING * scale_ratio
            )

            font = get_font(
                font_path,
                font_size
            )

            max_line_width = max(
                measure_line_width(
                    measure_draw,
                    line,
                    font,
                    letter_spacing,
                    SPACE_SCALE
                )
                for line in lines
            )

            available_width = (
                width -
                left_margin -
                right_margin
            )

            if max_line_width <= available_width:
                break

            if font_size <= MIN_FONT_SIZE_PX:
                break

            shrink_ratio = (
                available_width /
                max_line_width
            )

            font_size = max(
                MIN_FONT_SIZE_PX,
                int(font_size * shrink_ratio * 0.97),
            )

        auto_fit_applied = (
            font_size < initial_font_size
        )

    # --------------------------------------------------------
    # AUTO-FIT VERTIKAL untuk alamat 4+ baris
    # --------------------------------------------------------

    vertical_auto_fit_applied = False
    vertical_limit_reached = False

    while True:

        candidate_ratio = (
            font_size /
            REFERENCE_FONT_SIZE
        )

        bottom = round(
            REFERENCE_BOTTOM_MARGIN * candidate_ratio
        )

        spacing = round(
            REFERENCE_LINE_SPACING * candidate_ratio
        )

        top_baseline = (
            height -
            bottom -
            spacing * (len(lines) - 1)
        )

        if top_baseline >= font_size or font_size <= 8:

            vertical_limit_reached = (
                top_baseline < font_size
            )

            break

        vertical_auto_fit_applied = True

        font_size = max(
            8,
            font_size - max(1, int(font_size * 0.08))
        )

        scale_ratio = (
            font_size /
            REFERENCE_FONT_SIZE
        )

        left_margin = round(
            REFERENCE_LEFT_MARGIN * scale_ratio
        )

        right_margin = left_margin

        letter_spacing = (
            REFERENCE_LETTER_SPACING * scale_ratio
        )

        font = get_font(
            font_path,
            font_size
        )

        if true_uniform_lock:

            available_width = max(
                1,
                width - left_margin - right_margin
            )

            wrapped_lines = []

            for original_line in parse_timestamp(
                raw_timestamp_text
            ):

                wrapped_lines.extend(
                    wrap_line_to_width(
                        measure_draw,
                        original_line,
                        font,
                        letter_spacing,
                        SPACE_SCALE,
                        available_width,
                    )
                )

            lines = wrapped_lines

            wrap_applied = (
                len(lines) != original_line_count
            )

        else:

            auto_fit_applied = True

    if vertical_auto_fit_applied:
        auto_fit_applied = True

    # --------------------------------------------------------
    # Lanjut seperti biasa dengan font_size FINAL hasil auto-fit
    # --------------------------------------------------------

    outline_width = max(
        1,
        round(
            REFERENCE_OUTLINE_WIDTH *
            scale_ratio
        )
    )

    bottom_margin = round(
        REFERENCE_BOTTOM_MARGIN *
        scale_ratio
    )

    line_spacing = round(
        REFERENCE_LINE_SPACING *
        scale_ratio
    )

    outline_offset_x = round(
        REFERENCE_OUTLINE_OFFSET_X *
        scale_ratio
    )

    outline_offset_y = round(
        REFERENCE_OUTLINE_OFFSET_Y *
        scale_ratio
    )

    pil_image = Image.fromarray(
        image_cv
    )

    draw = ImageDraw.Draw(
        pil_image
    )

    last_baseline = (
        height -
        bottom_margin
    )

    first_baseline = (
        last_baseline -
        line_spacing * (len(lines) - 1)
    )

    baselines = [
        first_baseline + (line_spacing * index)
        for index in range(len(lines))
    ]

    # --------------------------------------------------------
    # FIX BOLD STRENGTH
    # --------------------------------------------------------
    # Slider 1-100 sekarang dipetakan ke ketebalan pixel yang
    # lebih terasa. Nilai maksimal tetap dibatasi secara
    # proporsional terhadap ukuran font.
    #
    # Pillow menggunakan stroke_width integer, sehingga tidak
    # setiap angka slider harus menghasilkan pixel yang berbeda.
    # --------------------------------------------------------

    bold_strength_percent = max(
        1,
        min(100, int(bold_strength_percent))
    )

    if bold_enabled:

        max_bold_px = max(
            2,
            min(
                8,
                round(font_size * 0.06)
            )
        )

        bold_offset_px = 1 + round(
            (
                (bold_strength_percent - 1) / 99
            ) * (
                max_bold_px - 1
            )
        )

    else:

        bold_offset_px = 0

    for line, baseline in zip(
        lines,
        baselines
    ):

        draw_timestamp(
            draw,
            line,
            left_margin,
            baseline,
            font,
            outline_width,
            letter_spacing,
            SPACE_SCALE,
            outline_offset_x,
            outline_offset_y,
            bold_enabled=bold_enabled,
            bold_offset_px=bold_offset_px,
        )

    info = {
        "lines": lines,
        "line_count": len(lines),
        "font_size": font_size,
        "scale_ratio": scale_ratio,
        "outline_width": outline_width,
        "letter_spacing": letter_spacing,
        "left_margin": left_margin,
        "bottom_margin": bottom_margin,
        "line_spacing": line_spacing,
        "auto_fit_applied": auto_fit_applied,
        "font_size_percent": font_size_percent,
        "font_size_mode": font_size_mode,
        "fixed_font_size_px": fixed_font_size_px,
        "font_size_px_override": font_size_px_override,
        "preserve_locked_font_size": preserve_locked_font_size,
        "true_uniform_lock": true_uniform_lock,
        "wrap_applied": wrap_applied,
        "original_line_count": original_line_count,
        "initial_font_size": initial_font_size,
        "sizing_basis": sizing_basis,
        "bold_enabled": bold_enabled,
        "font_name": "AVHershey Simplex Medium",
        "bold_mode": "True synthetic bold" if bold_enabled else "Normal",
        "bold_strength_px": bold_offset_px,
        "bold_strength_percent": bold_strength_percent if bold_enabled else 0,
        "first_baseline": first_baseline,
        "vertical_overflow_warning": vertical_limit_reached,
        "vertical_auto_fit_applied": vertical_auto_fit_applied,
        "locked_size_adjusted_for_height": bool(
            true_uniform_lock and vertical_auto_fit_applied
        ),
    }

    return pil_image, info


def generate_timestamp_with_template(
    image_cv,
    raw_timestamp_text,
    *args,
    template=None,
    **kwargs
):
    """Always use the untouched Original AVHershey bottom-left renderer.

    The Batch NPSN adapter handles its requested GPS line ORDER separately
    and deliberately passes template='classic' into this function. Do not
    re-enable the legacy top-left renderer here: both preview and export must
    match the Original font, margins, and outline in every generate mode.
    """

    return generate_timestamp_image(
        image_cv,
        raw_timestamp_text,
        *args,
        **kwargs
    )


# ============================================================
# STREAMLIT UI CONFIG & MODERN STYLING
# ============================================================

st.set_page_config(
    page_title="Timestamp Generator | GPS Camera Style",
    page_icon="🕒",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# PYX SERVER MONITOR
# ============================================================

from pyx_monitor_agent import start_monitoring

monitor_active = start_monitoring()

from pyx_monitor_agent import _setting as _pyx_maintenance_setting
from pyx_maintenance import read_status as _pyx_read_maintenance
from pyx_maintenance_ui import (
    render_maintenance_html as _pyx_maintenance_html,
    display_live_html as _pyx_display_live_html
)

import time as _pyx_maintenance_time

_pyx_ctrl_url = _pyx_maintenance_setting("PYX_METRICS_URL")
_pyx_ctrl_token = _pyx_maintenance_setting("PYX_METRICS_WRITE_TOKEN")
_pyx_ctrl_app_id = (
    _pyx_maintenance_setting("PYX_METRICS_APP_ID")
    or "timestamp-pyx"
)

_pyx_maintenance_status = _pyx_read_maintenance(
    _pyx_ctrl_url,
    _pyx_ctrl_token,
    _pyx_ctrl_app_id
)

st.session_state["_pyx_maintenance_page_visible"] = (
    _pyx_maintenance_status.enabled
)


@st.fragment(run_every="30s")
def _pyx_maintenance_watch():

    status = _pyx_read_maintenance(
        _pyx_ctrl_url,
        _pyx_ctrl_token,
        _pyx_ctrl_app_id
    )

    if status.enabled != st.session_state.get(
        "_pyx_maintenance_page_visible",
        False
    ):

        st.rerun()

    if status.enabled:

        st.markdown(
            """
            <style>
            .stApp { background: #071122 !important; }
            [data-testid="stAppViewContainer"],
            [data-testid="stMain"] {
                background: #071122 !important;
            }
            [data-testid="stToolbar"],
            [data-testid="stAppToolbar"],
            [data-testid="stHeader"],
            #MainMenu,
            footer {
                display: none !important;
            }
            .block-container {
                max-width: 1060px !important;
                padding-top: 5vh !important;
                padding-bottom: 3vh !important;
            }
            </style>
            """,
            unsafe_allow_html=True
        )

        _pyx_display_live_html(
            st,
            _pyx_maintenance_html(
                status,
                now=_pyx_maintenance_time.time()
            ),
            fallback_height=730
        )

    elif status.phase == "warning":

        from datetime import (
            datetime as _pyx_datetime,
            timezone as _pyx_timezone,
            timedelta as _pyx_timedelta
        )

        start_wib = _pyx_datetime.fromtimestamp(
            status.starts_ts,
            tz=_pyx_timezone(
                _pyx_timedelta(hours=7)
            )
        ).strftime("%H:%M WIB")

        st.warning(
            f"⚠️ Maintenance terjadwal mulai pukul {start_wib}. "
            "Simpan hasil dan selesaikan pekerjaan yang sedang berjalan."
        )


_pyx_maintenance_watch()

if _pyx_maintenance_status.enabled:
    st.stop()


# ============================================================
# PYX USAGE MONITOR
# ============================================================

try:

    from pyx_monitor_activity import mark_session as _pyx_mark_session
    from pyx_monitor_activity import record_event as _pyx_record_event

except ImportError:

    def _pyx_mark_session(*args, **kwargs):
        return None

    def _pyx_record_event(*args, **kwargs):
        return None


st.caption(
    "PYX Monitor Agent: "
    + ("AKTIF" if monitor_active else "TIDAK AKTIF")
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    [data-testid="stToolbar"],
    [data-testid="stAppToolbar"],
    [data-testid="stHeader"],
    header[data-testid="stHeader"],
    [data-testid="stHeaderActionElements"],
    [data-testid="stAppToolbarActionButton"],
    [data-testid="stAppToolbarButton"],
    [data-testid="stMainMenu"],
    [data-testid="stDecoration"],
    #MainMenu,
    #GithubIcon,
    [class*="viewerBadge_container"],
    [class*="styles_viewerBadge"],
    [class*="viewerBadge_link"],
    [class*="viewerBadge_text"] {
        display: none !important;
        visibility: hidden !important;
    }

    div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 14px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.04);
        border: 1px solid rgba(140, 140, 140, 0.16);
        transition: all 0.2s ease-in-out;
    }

    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin-bottom: 0.2rem;
    }

    .hero-badge {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 20px;
        background: linear-gradient(135deg, #2563eb, #3b82f6);
        color: white !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.6rem;
    }

    .hero-desc {
        color: var(--text-color, #6b7280);
        font-size: 0.95rem;
        margin-bottom: 1.2rem;
    }

    .stepper-container {
        display: flex;
        gap: 8px;
        margin-bottom: 1.5rem;
        flex-wrap: wrap;
    }

    .step-pill {
        flex: 1 1 auto;
        min-width: 140px;
        padding: 8px 12px;
        border-radius: 10px;
        font-size: 0.82rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 6px;
        border: 1px solid rgba(140, 140, 140, 0.2);
        background: rgba(140, 140, 140, 0.06);
    }

    .step-pill.active {
        border-color: #3b82f6;
        background: rgba(59, 130, 246, 0.1);
        color: #2563eb;
    }

    .step-pill.done {
        border-color: #10b981;
        background: rgba(16, 185, 129, 0.1);
        color: #059669;
    }

    div[data-testid="stDownloadButton"] button,
    div[data-testid="stButton"] button {
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1rem;
        transition: transform 0.1s ease, box-shadow 0.2s ease;
    }

    div[data-testid="stButton"] button:hover {
        transform: translateY(-1px);
    }

    div[data-testid="stMetric"] {
        background-color: rgba(140, 140, 140, 0.07);
        border: 1px solid rgba(140, 140, 140, 0.14);
        border-radius: 12px;
        padding: 10px 14px;
    }

    div[data-testid="stMetric"] label {
        font-weight: 600;
        font-size: 0.8rem;
    }

    .info-card {
        padding: 12px 16px;
        border-radius: 10px;
        background: rgba(140, 140, 140, 0.06);
        border-left: 4px solid #3b82f6;
        margin: 10px 0;
        font-size: 0.9rem;
    }

    .stApp {
        --pyx-page-bg: color-mix(in srgb, var(--background-color, #fffafd) 96%, #c9488c 4%);
        --pyx-card-bg: color-mix(in srgb, var(--secondary-background-color, #ffffff) 93%, var(--background-color, #fffafd) 7%);
        --pyx-radio-bg: color-mix(in srgb, var(--secondary-background-color, #fbeaf2) 89%, #bb3f7e 11%);
        --pyx-border: color-mix(in srgb, var(--text-color, #26212b) 15%, transparent);
        --pyx-muted: color-mix(in srgb, var(--text-color, #26212b) 72%, var(--background-color, #fffafd) 28%);
        background: var(--pyx-page-bg) !important;
        color: var(--text-color, #26212b);
    }

    .block-container {
        max-width: 1700px !important;
        padding-top: 1.1rem;
        padding-bottom: 1.4rem;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--pyx-card-bg, var(--secondary-background-color, #ffffff));
        border-color: var(--pyx-border, rgba(140,140,140,.16)) !important;
        color: var(--text-color, #26212b);
    }

    .hero-badge {
        background: linear-gradient(135deg, #be3d7d, #da70a5);
    }

    .hero-title {
        font-size: 1.6rem;
        color: var(--text-color, #26212b);
    }

    .hero-desc {
        margin-bottom: .45rem;
    }

    .workspace-topline {
        color: var(--pyx-muted, var(--text-color, #26212b));
        font-size: .85rem;
        font-weight: 700;
        margin-bottom: .25rem;
    }

    div[data-testid="stRadio"] > div[role="radiogroup"] {
        background: var(--pyx-radio-bg, var(--secondary-background-color, #fbeaf2));
        border: 1px solid var(--pyx-border, rgba(140,140,140,.16));
        border-radius: 12px;
        padding: 6px 8px;
        gap: 8px;
    }

    div[data-testid="stRadio"] > div[role="radiogroup"] label {
        border-radius: 9px;
        padding: 4px 12px;
        color: var(--text-color, #26212b) !important;
    }

    div[data-testid="stRadio"] > div[role="radiogroup"] label p,
    div[data-testid="stRadio"] > div[role="radiogroup"] label span {
        color: var(--text-color, #26212b) !important;
    }

    div[data-testid="stDownloadButton"] button[kind="primary"],
    div[data-testid="stButton"] button[kind="primary"] {
        background: #bb3f7e;
        border-color: #bb3f7e;
        color: #ffffff;
    }

    div[data-testid="stDownloadButton"] button[kind="primary"]:hover,
    div[data-testid="stButton"] button[kind="primary"]:hover {
        background: #9c2e68;
        border-color: #9c2e68;
        color: #ffffff;
    }

    .workspace-footnote {
        font-size: .78rem;
        color: var(--pyx-muted, var(--text-color, #26212b));
    }

    .info-card {
        color: var(--text-color, #26212b);
    }

    div[data-testid="stVerticalBlock"] {
        gap: .5rem;
    }

    div[data-testid="stTabs"] button[role="tab"] {
        padding: .45rem .55rem;
        font-size: .82rem;
    }

    div[data-testid="stFileUploader"] section {
        min-height: 58px;
        padding: .5rem;
    }

    .block-container {
        padding-top: .55rem;
    }

    div[data-testid="stImage"] img {
        max-height: 520px;
        object-fit: contain;
    }

    .footer-text {
        text-align: center;
        font-size: 0.82rem;
        opacity: 0.75;
        padding-top: 1rem;
    }

    @media (prefers-color-scheme: dark) {

        :root {
            color-scheme: dark;
        }

        .stApp {
            --background-color: #11131e;
            --secondary-background-color: #222536;
            --text-color: #f3f1f7;
            --pyx-page-bg: #11131e;
            --pyx-card-bg: #202333;
            --pyx-radio-bg: #33243b;
            --pyx-border: #43455b;
            --pyx-muted: #bec0ce;
            background-color: #11131e !important;
            color: #f3f1f7 !important;
        }

        body,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"],
        section.main {
            background-color: #11131e !important;
            color: #f3f1f7 !important;
        }

        .stApp .hero-title,
        .stApp .hero-desc,
        .stApp .workspace-topline,
        .stApp [data-testid="stMarkdownContainer"] h1,
        .stApp [data-testid="stMarkdownContainer"] h2,
        .stApp [data-testid="stMarkdownContainer"] h3,
        .stApp [data-testid="stMarkdownContainer"] h4,
        .stApp [data-testid="stMarkdownContainer"] strong,
        .stApp [data-testid="stWidgetLabel"] p,
        .stApp [data-testid="stRadio"] label p,
        .stApp [data-testid="stCheckbox"] label p,
        .stApp [data-testid="stToggle"] label p,
        .stApp [data-testid="stSelectbox"] label,
        .stApp [data-testid="stTextInput"] label,
        .stApp [data-testid="stTextArea"] label,
        .stApp [data-testid="stFileUploader"] label,
        .stApp [data-testid="stSlider"] label,
        .stApp [data-testid="stNumberInput"] label {
            color: #f3f1f7 !important;
        }

        .stApp [data-testid="stCaptionContainer"] p,
        .stApp .workspace-footnote,
        .stApp .footer-text {
            color: #c3c3d1 !important;
        }

        .stApp div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #202333 !important;
            border-color: #43455b !important;
            color: #f3f1f7 !important;
        }

        .stApp div[data-testid="stRadio"] > div[role="radiogroup"] {
            background-color: #33243b !important;
            border-color: #55405c !important;
        }

        .stApp div[data-testid="stRadio"] > div[role="radiogroup"] label,
        .stApp div[data-testid="stRadio"] > div[role="radiogroup"] label span,
        .stApp div[data-testid="stRadio"] > div[role="radiogroup"] label p {
            color: #f3f1f7 !important;
        }

        .stApp [data-baseweb="input"],
        .stApp [data-baseweb="select"] > div,
        .stApp [data-baseweb="textarea"],
        .stApp textarea,
        .stApp input[type="text"],
        .stApp input[type="number"],
        .stApp input[type="password"] {
            background-color: #272a3b !important;
            border-color: #555569 !important;
            color: #f3f1f7 !important;
        }

        .stApp input::placeholder,
        .stApp textarea::placeholder {
            color: #c1bece !important;
            opacity: 0.85;
        }

        .stApp [data-testid="stFileUploader"] section {
            background-color: #272a3b !important;
            border-color: #555569 !important;
            color: #f3f1f7 !important;
        }

        .stApp [data-testid="stFileUploader"] section * {
            color: #f3f1f7 !important;
        }

        .stApp [data-testid="stFileUploader"] section button {
            background-color: #35374a !important;
            border-color: #6b657b !important;
            color: #f3f1f7 !important;
        }

        .stApp [data-testid="stMetric"] {
            background-color: #282b3b !important;
            border-color: #43455b !important;
        }

        .stApp [data-testid="stMetric"] *,
        .stApp [data-testid="stMetricLabel"] *,
        .stApp [data-testid="stMetricValue"] * {
            color: #f3f1f7 !important;
        }

        .stApp [data-testid="stTabs"] button[role="tab"],
        .stApp [data-testid="stTabs"] button[role="tab"] * {
            color: #e8e2ed !important;
        }

        .stApp [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            background-color: #362440 !important;
            border-color: #d75c9b !important;
        }

        .stApp .info-card {
            background-color: #272a3b !important;
            color: #f3f1f7 !important;
            border-left-color: #d75c9b !important;
        }
    }

    @media (prefers-color-scheme: light) {

        :root {
            color-scheme: light;
        }

        .stApp {
            --background-color: #fffafd;
            --secondary-background-color: #ffffff;
            --text-color: #26212b;
            --pyx-page-bg: #fffafd;
            --pyx-card-bg: #ffffff;
            --pyx-radio-bg: #fbeaf2;
            --pyx-border: #f0dfe8;
            --pyx-muted: #766a75;
            background-color: #fffafd !important;
            color: #26212b !important;
        }

        body,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"],
        section.main {
            background-color: #fffafd !important;
            color: #26212b !important;
        }

        .stApp .hero-title,
        .stApp .hero-desc,
        .stApp .workspace-topline,
        .stApp [data-testid="stMarkdownContainer"] h1,
        .stApp [data-testid="stMarkdownContainer"] h2,
        .stApp [data-testid="stMarkdownContainer"] h3,
        .stApp [data-testid="stMarkdownContainer"] h4,
        .stApp [data-testid="stMarkdownContainer"] strong,
        .stApp [data-testid="stWidgetLabel"] p,
        .stApp [data-testid="stRadio"] label p,
        .stApp [data-testid="stCheckbox"] label p,
        .stApp [data-testid="stToggle"] label p,
        .stApp [data-testid="stSelectbox"] label,
        .stApp [data-testid="stTextInput"] label,
        .stApp [data-testid="stTextArea"] label,
        .stApp [data-testid="stFileUploader"] label,
        .stApp [data-testid="stSlider"] label,
        .stApp [data-testid="stNumberInput"] label {
            color: #26212b !important;
        }

        .stApp [data-testid="stCaptionContainer"] p,
        .stApp .workspace-footnote,
        .stApp .footer-text {
            color: #766a75 !important;
        }

        .stApp div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff !important;
            border-color: #f0dfe8 !important;
            color: #26212b !important;
        }

        .stApp div[data-testid="stRadio"] > div[role="radiogroup"] {
            background-color: #fbeaf2 !important;
            border-color: #f0cfe0 !important;
        }

        .stApp div[data-testid="stRadio"] > div[role="radiogroup"] label,
        .stApp div[data-testid="stRadio"] > div[role="radiogroup"] label span,
        .stApp div[data-testid="stRadio"] > div[role="radiogroup"] label p {
            color: #26212b !important;
        }

        .stApp [data-baseweb="input"],
        .stApp [data-baseweb="select"] > div,
        .stApp [data-baseweb="textarea"],
        .stApp textarea,
        .stApp input[type="text"],
        .stApp input[type="number"],
        .stApp input[type="password"] {
            background-color: #ffffff !important;
            border-color: #d9cbd5 !important;
            color: #26212b !important;
        }

        .stApp input::placeholder,
        .stApp textarea::placeholder {
            color: #7b7180 !important;
            opacity: .9;
        }

        .stApp [data-testid="stFileUploader"] section {
            background-color: #fff7fb !important;
            border-color: #e9c6d7 !important;
            color: #26212b !important;
        }

        .stApp [data-testid="stFileUploader"] section * {
            color: #26212b !important;
        }

        .stApp [data-testid="stFileUploader"] section button {
            background-color: #ffffff !important;
            border-color: #d9cbd5 !important;
            color: #26212b !important;
        }

        .stApp [data-testid="stMetric"] {
            background-color: #fbf2f7 !important;
            border-color: #f0dfe8 !important;
        }

        .stApp [data-testid="stMetric"] *,
        .stApp [data-testid="stMetricLabel"] *,
        .stApp [data-testid="stMetricValue"] * {
            color: #26212b !important;
        }

        .stApp [data-testid="stTabs"] button[role="tab"],
        .stApp [data-testid="stTabs"] button[role="tab"] * {
            color: #26212b !important;
        }

        .stApp [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            background-color: #fde9f3 !important;
            border-color: #bb3f7e !important;
        }

        .stApp .info-card {
            background-color: #fceef6 !important;
            color: #26212b !important;
            border-left-color: #bb3f7e !important;
        }
    }
        /* PYX Glass UI: presentation-only overrides; no engine or widget behavior changes. */
    .stApp {
        background:
            radial-gradient(ellipse at 8% 4%, rgba(190, 61, 125, .13), transparent 34%),
            radial-gradient(ellipse at 92% 12%, rgba(59, 130, 246, .11), transparent 32%),
            var(--pyx-page-bg, var(--background-color, #f7f8fc)) !important;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: color-mix(in srgb, var(--pyx-card-bg, #ffffff) 78%, transparent) !important;
        border: 1px solid color-mix(in srgb, var(--pyx-border, #aab2c5) 82%, transparent) !important;
        border-radius: 18px !important;
        box-shadow: 0 10px 30px rgba(20, 28, 48, .07), inset 0 1px 0 rgba(255,255,255,.24) !important;
        -webkit-backdrop-filter: blur(12px) saturate(135%);
        backdrop-filter: blur(12px) saturate(135%);
    }

    div[data-testid="stMetric"],
    div[data-testid="stFileUploader"] section,
    div[data-testid="stRadio"] > div[role="radiogroup"],
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    div[data-testid="stTextInput"] div[data-baseweb="input"],
    div[data-testid="stTextArea"] textarea {
        border-radius: 14px !important;
        border-color: color-mix(in srgb, var(--pyx-border, #aab2c5) 78%, transparent) !important;
        background: color-mix(in srgb, var(--secondary-background-color, #ffffff) 82%, transparent) !important;
    }

    div[data-testid="stButton"] button,
    div[data-testid="stDownloadButton"] button {
        border-radius: 13px !important;
        transition: transform .16s ease, box-shadow .16s ease, filter .16s ease;
    }

    div[data-testid="stButton"] button:hover,
    div[data-testid="stDownloadButton"] button:hover {
        transform: translateY(-1px);
        box-shadow: 0 7px 18px rgba(30, 41, 59, .12);
        filter: brightness(1.025);
    }

    @media (max-width: 760px) {
        .block-container {
            padding-left: .8rem !important;
            padding-right: .8rem !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 14px !important;
            -webkit-backdrop-filter: blur(7px) saturate(120%);
            backdrop-filter: blur(7px) saturate(120%);
        }
    }

    @media (prefers-reduced-motion: reduce) {
        div[data-testid="stButton"] button,
        div[data-testid="stDownloadButton"] button {
            transition: none !important;
        }
    }

</style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SESSION STATE AWAL
# ============================================================

DEFAULTS = {
    "uploader_version": 0,
    "generated_result": None,
    "last_ocr_signature": None,
}

for state_key, default_value in DEFAULTS.items():

    if state_key not in st.session_state:

        st.session_state[state_key] = default_value


def reset_app():

    st.session_state.uploader_version += 1

    st.session_state.last_ocr_signature = None

    st.session_state.generated_result = None

    st.session_state.pop(
        'v95_last_generated_single',
        None
    )


uploader_version = st.session_state.uploader_version

timestamp_key = f"timestamp_box_{uploader_version}"
coordinate_key = f"coordinate_box_{uploader_version}"

if coordinate_key not in st.session_state:

    st.session_state[coordinate_key] = first_nonempty_line(
        st.session_state.get(timestamp_key, "")
    )


def sync_coordinate_into_timestamp():

    st.session_state[timestamp_key] = replace_first_line(
        st.session_state.get(timestamp_key, ""),
        st.session_state.get(coordinate_key, ""),
    )

    st.session_state.generated_result = None


def sync_coordinate_from_timestamp():

    st.session_state[coordinate_key] = first_nonempty_line(
        st.session_state.get(timestamp_key, "")
    )

    st.session_state.generated_result = None


# ============================================================
# MODE APLIKASI
# ============================================================

st.markdown(
    '<div class="hero-badge">✨ V9.5.2 • Workspace Ringkas + JPG Converter</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-title">🕒 AutoTimestamp Studio</div>',
    unsafe_allow_html=True
)

st.caption(
    "Upload • OCR • Atur • Generate • Download — pilih mode kerja di bawah ini."
)

app_mode = st.radio(
    "Mode",
    [
        "📷 Satu Foto",
        "🗂️ Batch Manual",
        "🗂️ Batch NPSN Online",
        "🖼️ Konverter JPG"
    ],
    horizontal=True,
    label_visibility="collapsed",
)


# ============================================================
# TEMPLATE SWITCH
# ============================================================

if app_mode != "🖼️ Konverter JPG":

    _npsn_template_mode = (
        app_mode == "🗂️ Batch NPSN Online"
    )

    _template_widget_key = (
        "pyx_geotag_template_label_npsn"
        if _npsn_template_mode
        else "pyx_geotag_template_label"
    )

    _template_default = (
        TEMPLATE_CAMERA_GPS
        if _npsn_template_mode
        else TEMPLATE_CLASSIC
    )

    _template_labels = list(TEMPLATE_OPTIONS)

    if _npsn_template_mode:

        _npsn_labels = {
            label.replace(
                "(atas kiri)",
                "(posisi Original)"
            ): template
            for label, template in TEMPLATE_OPTIONS.items()
        }

        _template_labels = list(_npsn_labels)
        _label_map = _npsn_labels

    else:

        _label_map = {
            label: code
            for label, code in TEMPLATE_OPTIONS.items()
            if code == TEMPLATE_CLASSIC
        }

        _template_labels = list(_label_map)

    _template_default_index = next(
        (
            idx
            for idx, label in enumerate(_template_labels)
            if _label_map[label] == _template_default
        ),
        0
    )

    _stored_label = st.session_state.get(
        _template_widget_key
    )

    if (
        _stored_label is not None
        and _stored_label not in _label_map
    ):

        _previous_template = TEMPLATE_OPTIONS.get(
            _stored_label
        )

        st.session_state[_template_widget_key] = next(
            (
                label
                for label, code in _label_map.items()
                if code == _previous_template
            ),
            _template_labels[_template_default_index],
        )

        if (
            not _npsn_template_mode
            and _previous_template == TEMPLATE_CAMERA_GPS
        ):

            st.session_state['generated_result'] = None
            st.session_state['batch_manual_generated_result'] = None

    selected_template_label = st.selectbox(
        "🎨 Template Geotag",
        options=_template_labels,
        index=_template_default_index,
        key=_template_widget_key,
        help=(
            "Batch NPSN: Kamera GPS mengubah urutan alamat → waktu → koordinat "
            "tanpa mengubah posisi/font geotag yang sebelumnya."
            if _npsn_template_mode
            else
            "Original: koordinat → alamat → waktu; posisi kiri bawah dan font AVHershey."
        ),
    )

    st.session_state['pyx_geotag_template'] = (
        _label_map[selected_template_label]
    )

    if _npsn_template_mode:

        st.caption(
            "Build Template NPSN: V9.5.2.4.21 · Urutan Baru, Posisi Tetap"
        )

        st.info(
            "🎨 **Template Generate Batch NPSN: "
            +
            (
                "Kamera GPS (alamat → tanggal/jam → koordinat; posisi dan font Original tetap)"
                if st.session_state['pyx_geotag_template'] == TEMPLATE_CAMERA_GPS
                else
                "Original (koordinat → alamat → tanggal/jam; posisi tidak berubah)"
            )
            +
            "**. Live Preview dan JPG di ZIP mengikuti pilihan ini."
        )


# ============================================================
# USAGE SESSION
# ============================================================

_pyx_menu_lookup = {
    "📷 Satu Foto": "satu_foto",
    "🗂️ Batch Manual": "batch_manual",
    "🗂️ Batch NPSN Online": "batch_npsn",
    "🖼️ Konverter JPG": "jpg_converter",
}

if "pyx_usage_session_id" not in st.session_state:

    st.session_state["pyx_usage_session_id"] = secrets.token_hex(16)

st.session_state["pyx_usage_menu"] = _pyx_menu_lookup.get(
    app_mode,
    "satu_foto"
)

_pyx_mark_session(
    st.session_state["pyx_usage_session_id"],
    st.session_state["pyx_usage_menu"]
)


@st.fragment(run_every="60s")
def _pyx_presence_heartbeat():

    _pyx_mark_session(
        st.session_state["pyx_usage_session_id"],
        st.session_state["pyx_usage_menu"]
    )


_pyx_presence_heartbeat()


# ============================================================
# KONVERTER JPG
# ============================================================

if app_mode == "🖼️ Konverter JPG":

    try:

        import jpg_converter_ui

    except (ImportError, KeyError) as exc:

        import logging as _pyx_logging

        _pyx_logging.exception(
            "Konverter JPG gagal diimpor"
        )

        st.error(
            "Konverter JPG belum dapat dimuat. Menu lainnya tetap tersedia."
        )

        st.caption(
            f"Tipe error: {type(exc).__name__}. Periksa Manage app → Logs."
        )

        st.stop()

    jpg_converter_ui.render_jpg_converter()

    st.stop()


# ============================================================
# BATCH MANUAL
# ============================================================

if app_mode == "🗂️ Batch Manual":

    try:

        import batch_manual

    except (ImportError, KeyError) as exc:

        import logging as _pyx_logging

        _pyx_logging.exception(
            "Batch Manual gagal diimpor; cek dependency di Streamlit Cloud"
        )

        st.error(
            "Batch Manual belum dapat dimuat. Menu lain tetap bisa digunakan."
        )

        st.caption(
            f"Tipe error: {type(exc).__name__}. Periksa Manage app → Logs "
            "untuk menemukan modul atau key penyebabnya."
        )

        st.stop()

    batch_manual_signature = inspect.signature(
        batch_manual.render_batch_mode
    )

    if "ocr_extract_text_fn" not in batch_manual_signature.parameters:

        st.error(
            "❌ File versi tidak sinkron: app.py sudah V9.4, tetapi batch_manual.py masih versi lama. "
            "Ganti app.py DAN batch_manual.py dari paket versi yang sama, lalu reboot aplikasi."
        )

        st.code(
            "File wajib sinkron: app.py + batch_manual.py + requirements.txt"
        )

        st.stop()

    batch_manual.render_batch_mode(
        uploader_version=uploader_version,
        load_image_fn=load_pil_image_fixed_orientation,
        generate_timestamp_fn=generate_timestamp_with_template,
        ocr_extract_text_fn=ocr_extract_text_gemini,
    )

    st.stop()


# ============================================================
# BATCH NPSN ONLINE
# ============================================================

if app_mode == "🗂️ Batch NPSN Online":

    try:

        import batch_npsn

    except (ImportError, KeyError) as exc:

        import logging as _pyx_logging

        _pyx_logging.exception(
            "Batch NPSN gagal diimpor"
        )

        st.error(
            "Batch NPSN Online belum dapat dimuat. Menu lainnya tetap tersedia."
        )

        st.caption(
            f"Tipe error: {type(exc).__name__}. Periksa Manage app → Logs."
        )

        st.stop()

    batch_npsn.render_batch_mode(
        uploader_version=uploader_version,
        load_image_fn=load_pil_image_fixed_orientation,
        generate_timestamp_fn=generate_timestamp_with_template,
    )

    st.stop()


# ============================================================
# V9.4 WORKSPACE
# ============================================================

controls_col, preview_col = st.columns(
    [1.05, 1.35],
    gap="large"
)


# ============================================================
# INPUT & PENGATURAN
# ============================================================

with controls_col:

    st.markdown("#### 🧰 Input & Pengaturan")

    with st.container(border=False):

        # ----------------------------------------------------
        # FOTO UTAMA
        # ----------------------------------------------------

        with st.container(border=True):

            st.markdown("**📷 Foto utama**")
            st.markdown("##### 1. Upload foto")

            image_cv = None
            photo_file = None

            with st.container(border=True):

                photo_file = st.file_uploader(
                    "Pilih file foto (JPG, JPEG, PNG)",
                    type=["jpg", "jpeg", "png"],
                    key=f"photo_uploader_{uploader_version}",
                    help=(
                        "Foto akan dinormalisasi orientasi EXIF-nya "
                        "secara otomatis agar watermark selalu tegak lurus."
                    )
                )

                if photo_file is not None:

                    try:

                        photo_pil, (
                            original_width,
                            original_height
                        ) = cached_single_photo(
                            photo_file,
                            load_pil_image_fixed_orientation
                        )

                        image_cv = photo_pil

                    except Exception as error:

                        st.error(
                            f"❌ Foto tidak dapat dibaca: {error}"
                        )

                        image_cv = None

                    if image_cv is not None:

                        height = original_height
                        width = original_width

                        col_name, col_res, col_aspect = st.columns(3)

                        with col_name:

                            st.metric(
                                "📄 File",
                                (
                                    photo_file.name
                                    if len(photo_file.name) <= 18
                                    else photo_file.name[:15] + "..."
                                )
                            )

                        with col_res:

                            st.metric(
                                "📐 Resolusi",
                                f"{width} × {height} px"
                            )

                        with col_aspect:

                            aspect = (
                                width / height
                                if height > 0
                                else 1.0
                            )

                            aspect_label = (
                                "Landscape"
                                if aspect > 1.1
                                else (
                                    "Portrait"
                                    if aspect < 0.9
                                    else "Square"
                                )
                            )

                            st.metric(
                                "🧭 Orientasi",
                                f"{aspect_label} ({aspect:.2f})"
                            )

                else:

                    st.info(
                        "📷 **Belum ada foto yang dipilih.** "
                        "Silakan unggah foto utama yang ingin diberi watermark timestamp."
                    )


        # ----------------------------------------------------
        # UKURAN & GAYA TEKS
        # ----------------------------------------------------

        with st.container(border=True):

            st.markdown(
                "**🎨 Ukuran & gaya teks — langsung atur di sini**"
            )

            with st.container(border=False):

                st.caption(
                    "Font yang digunakan: **AVHershey Simplex Medium**. "
                    "Bold sekarang bisa diatur tingkat ketebalannya sendiri."
                )

                size_mode_label = st.selectbox(
                    "Metode Ukuran Timestamp",
                    [
                        "Smart Uniform (Sisi Terpendek) — Recommended",
                        "% Lebar Foto (Legacy)",
                        "Fixed Pixel",
                    ],
                    index=0,
                    help=(
                        "Smart Uniform memakai sisi terpendek agar ukuran "
                        "konsisten antara foto portrait dan landscape."
                    ),
                )

                if size_mode_label.startswith("Smart Uniform"):

                    selected_font_size_mode = "short_edge"

                elif size_mode_label.startswith("% Lebar"):

                    selected_font_size_mode = "width"

                else:

                    selected_font_size_mode = "fixed_px"

                style_col1, style_col2 = st.columns([2, 1])

                with style_col1:

                    if selected_font_size_mode == "fixed_px":

                        selected_fixed_font_size_px = st.number_input(
                            "Ukuran Timestamp (px)",
                            min_value=14,
                            max_value=400,
                            value=80,
                            step=1,
                            help=(
                                "Ukuran pixel tetap dan tidak mengikuti resolusi gambar."
                            ),
                        )

                        selected_font_size_percent = float(
                            DEFAULT_FONT_SIZE_PERCENT
                        )

                    else:

                        selected_font_size_percent = st.slider(
                            "Ukuran Timestamp (%)",
                            min_value=2.0,
                            max_value=8.0,
                            value=float(DEFAULT_FONT_SIZE_PERCENT),
                            step=0.1,
                            help=(
                                "Smart Uniform menghitung persen dari sisi terpendek; "
                                "mode Legacy dari lebar foto."
                            ),
                        )

                        selected_fixed_font_size_px = 80

                with style_col2:

                    selected_bold_enabled = st.toggle(
                        "Bold",
                        value=False,
                        help=(
                            "Aktifkan penebalan font. Ketebalannya bisa diatur di bawah."
                        ),
                    )

                if selected_bold_enabled:

                    selected_bold_strength_percent = st.slider(
                        "Ketebalan Bold",
                        min_value=1,
                        max_value=100,
                        value=25,
                        step=1,
                        help="1 = sangat tipis, 100 = paling tebal.",
                    )

                else:

                    selected_bold_strength_percent = 25

                size_preview = (
                    f"{int(selected_fixed_font_size_px)} px"
                    if selected_font_size_mode == "fixed_px"
                    else f"{selected_font_size_percent:.1f}%"
                )

                st.caption(
                    f"Preview setting: Font "
                    f"**{'DejaVu Sans · Kamera GPS' if st.session_state.get('pyx_geotag_template') == TEMPLATE_CAMERA_GPS else 'AVHershey Simplex Medium'}** "
                    f"| Metode **{size_mode_label}** "
                    f"| Ukuran **{size_preview}** "
                    f"| Bold: **{'Aktif' if selected_bold_enabled else 'Nonaktif'}**"
                    +
                    (
                        f" | Ketebalan: **{selected_bold_strength_percent}%**"
                        if selected_bold_enabled
                        else ""
                    )
                )


        # ----------------------------------------------------
        # OCR & TEKS TIMESTAMP
        # ----------------------------------------------------

        with st.container(border=True):

            st.markdown("**🔎 OCR & teks timestamp**")
            st.markdown("##### 2. Teks timestamp & OCR")

            with st.container(border=True):

                with st.container(border=False):

                    st.caption(
                        "💡 Format lama (koordinat di awal) atau format baru "
                        "(koordinat di akhir) **terdeteksi otomatis**, tanpa pilih template. "
                        "Alamat bisa 1, 2, 3, atau lebih baris; hasil OCR tetap dipisah "
                        "sesuai tampilan di gambar. Font dan posisi Original kiri bawah tidak berubah."
                    )

                with st.expander(
                    "📸 OCR screenshot — tempel atau upload",
                    expanded=False
                ):

                    gemini_api_key = st.secrets.get(
                        "GEMINI_API_KEY",
                        ""
                    )

                    if not gemini_api_key:

                        st.warning(
                            "⚠️ **`GEMINI_API_KEY` belum dikonfigurasi di Streamlit Secrets.** "
                            "Fitur OCR otomatis membutuhkan API key di pengaturan Secrets."
                        )

                    else:

                        st.caption(
                            "✨ **Gemini OCR Siap.** Screenshot area timestamp "
                            "(Win+Shift+S / Cmd+Shift+4), lalu paste di bawah atau unggah filenya."
                        )

                    col_paste_btn, col_upload_ocr = st.columns([1, 1])

                    with col_paste_btn:

                        if pbutton is None:

                            paste_result = None

                            st.caption(
                                "Paste clipboard tidak tersedia; silakan upload screenshot."
                            )

                        else:

                            try:

                                paste_result = pbutton(
                                    label="📋 Klik lalu Tekan Ctrl+V (Paste)",
                                    key=f"screenshot_paste_{uploader_version}"
                                )

                            except (ImportError, KeyError):

                                paste_result = None

                                st.caption(
                                    "Komponen paste bermasalah; upload screenshot tetap tersedia."
                                )

                    with col_upload_ocr:

                        screenshot_file = st.file_uploader(
                            "Atau upload screenshot",
                            type=["jpg", "jpeg", "png"],
                            key=f"screenshot_uploader_{uploader_version}",
                            label_visibility="collapsed"
                        )

                    screenshot_image = None

                    if (
                        paste_result is not None
                        and getattr(paste_result, "image_data", None) is not None
                    ):

                        try:

                            screenshot_image = ImageOps.exif_transpose(
                                paste_result.image_data
                            ).convert("RGB")

                        except Exception as error:

                            st.error(
                                f"❌ Screenshot hasil paste tidak dapat dibaca: {error}"
                            )

                            screenshot_image = None

                    elif screenshot_file is not None:

                        try:

                            screenshot_image = load_pil_image_fixed_orientation(
                                screenshot_file
                            )

                        except Exception as error:

                            st.error(
                                f"❌ Screenshot tidak dapat dibaca: {error}"
                            )

                            screenshot_image = None

                    if screenshot_image is not None:

                        compact_preview(
                            screenshot_image,
                            caption="Screenshot OCR",
                            bounds=(460, 150)
                        )

                        has_pasted_image = bool(
                            paste_result is not None
                            and getattr(paste_result, "image_data", None) is not None
                        )

                        screenshot_signature = screenshot_fingerprint(
                            screenshot_image,
                            upload_bytes=(
                                screenshot_file.getvalue()
                                if screenshot_file is not None and not has_pasted_image
                                else None
                            ),
                        )

                        already_processed = (
                            st.session_state.last_ocr_signature
                            == screenshot_signature
                        )

                        col_ocr_status, col_ocr_button = st.columns([3, 1])

                        with col_ocr_button:

                            rerun_ocr_clicked = st.button(
                                "🔁 OCR Ulang",
                                type="secondary",
                                disabled=not gemini_api_key,
                                use_container_width=True
                            )

                        should_run_ocr = (
                            gemini_api_key
                            and (
                                not already_processed
                                or rerun_ocr_clicked
                            )
                        )

                        if should_run_ocr:

                            try:

                                with col_ocr_status:

                                    with st.spinner(
                                        "⏳ Meminta Gemini membaca teks timestamp..."
                                    ):

                                        ocr_result = ocr_extract_text_gemini(
                                            screenshot_image,
                                            gemini_api_key
                                        )

                                st.session_state.last_ocr_signature = (
                                    screenshot_signature
                                )

                                if ocr_result:

                                    cleaned_ocr = normalize_ocr_lines(
                                        ocr_result
                                    )

                                    st.session_state[timestamp_key] = cleaned_ocr

                                    st.session_state[coordinate_key] = (
                                        first_nonempty_line(cleaned_ocr)
                                    )

                                    st.session_state.generated_result = None

                                    st.session_state[
                                        f"last_ocr_raw_{uploader_version}"
                                    ] = ocr_result

                                    _pyx_record_event(
                                        "ocr_satu_foto"
                                    )

                                    st.success(
                                        "✅ OCR berhasil. Kolom koordinat dan teks timestamp sudah terisi otomatis."
                                    )

                                    st.rerun()

                                else:

                                    st.warning(
                                        "⚠️ Gemini tidak mengembalikan teks apapun."
                                    )

                            except Exception as error:

                                st.error(
                                    f"❌ ERROR OCR GEMINI: {error}"
                                )

                        elif already_processed:

                            st.caption(
                                "✅ Screenshot ini sudah berhasil di-OCR."
                            )


                # ----------------------------------------------------
                # INPUT KOORDINAT & TIMESTAMP
                # ----------------------------------------------------

                st.markdown(
                    "**✍️ Koordinat & teks yang akan dicetak**"
                )

                st.text_input(
                    "📍 Koordinat — otomatis dari OCR (bisa dikoreksi)",
                    key=coordinate_key,
                    on_change=sync_coordinate_into_timestamp,
                    placeholder="-6.5500687, 107.4378152",
                    help=(
                        "Koordinat otomatis terdeteksi di baris mana pun. "
                        "Koreksi mengganti hanya baris GPS."
                    ),
                )

                timestamp_text = st.text_area(
                    "Isi Teks Timestamp (Bebas Jumlah Baris)",
                    height=210,
                    placeholder=(
                        "-5.7297568, 105.6231008\n"
                        "Sukaratu, Lampung Selatan, Lampung\n"
                        "18/8/2026 10:12:35 WIB"
                    ),
                    key=timestamp_key,
                    on_change=sync_coordinate_from_timestamp,
                    help=(
                        "Menerima 3, 4, 5, atau lebih baris OCR. "
                        "Tata letak baris dan urutan tetap mengikuti gambar."
                    )
                )

                if (
                    timestamp_text.strip()
                    and not coordinate_from_ocr(timestamp_text)
                ):

                    st.warning(
                        "⚠️ Tidak ditemukan tepat satu koordinat latitude, longitude yang valid. "
                        "Boleh di baris pertama atau terakhir. Periksa angka OCR."
                    )

                if st.session_state.get(
                    f"last_ocr_raw_{uploader_version}"
                ):

                    with st.expander(
                        "🔎 Lihat hasil OCR mentah (untuk pengecekan)",
                        expanded=False
                    ):

                        st.code(
                            st.session_state[
                                f"last_ocr_raw_{uploader_version}"
                            ],
                            language=None
                        )

                raw_lines = [
                    line.strip()
                    for line in timestamp_text.splitlines()
                    if line.strip()
                ]

                if len(raw_lines) > 0:

                    st.caption(
                        f"🟢 **Format siap**: Terdeteksi {len(raw_lines)} baris non-kosong."
                    )


# ============================================================
# SINGLE PHOTO FRESHNESS TOKEN
# ============================================================

v95_single_params = {
    'timestamp': timestamp_text,
    'template': st.session_state.get(
        'pyx_geotag_template',
        TEMPLATE_CLASSIC
    ),
    'font_size_percent': selected_font_size_percent,
    'font_size_mode': selected_font_size_mode,
    'fixed_font_size_px': selected_fixed_font_size_px,
    'bold_enabled': selected_bold_enabled,
    'bold_strength_percent': selected_bold_strength_percent,
}

v95_single_signature = input_signature(
    [photo_file] if photo_file is not None else [],
    v95_single_params
)

v95_single_stale = output_is_stale(
    st.session_state.get('v95_last_generated_single'),
    v95_single_signature
)


# ============================================================
# GENERATE ACTION
# ============================================================

st.markdown("##### 3. Generate")

photo_ready = image_cv is not None
timestamp_ready = bool(timestamp_text.strip())

with st.container(border=True):

    if not photo_ready or not timestamp_ready:

        missing = []

        if not photo_ready:
            missing.append("Upload Foto Utama (Langkah 1)")

        if not timestamp_ready:
            missing.append("Teks Timestamp (Langkah 2)")

        st.info(
            "⏳ **Menunggu input**: Lengkapi "
            + " & ".join(missing)
            + " untuk mengaktifkan tombol."
        )

    generate_clicked = st.button(
        "🚀 GENERATE TIMESTAMP SEKARANG",
        type="primary",
        disabled=not (photo_ready and timestamp_ready),
        use_container_width=True
    )

    if generate_clicked:

        try:

            with image_job_slot(), st.spinner(
                "🖌️ Sedang merender font Hershey Simplex & menggambar timestamp..."
            ):

                photo_file.seek(0)

                full_resolution_cv = np.array(
                    load_pil_image_fixed_orientation(photo_file)
                )

                pil_image, info = generate_timestamp_with_template(
                    full_resolution_cv,
                    timestamp_text,
                    font_size_percent=selected_font_size_percent,
                    font_size_mode=selected_font_size_mode,
                    fixed_font_size_px=selected_fixed_font_size_px,
                    bold_enabled=selected_bold_enabled,
                    bold_strength_percent=selected_bold_strength_percent,
                )

            # ------------------------------------------------
            # SIAPKAN FILE DOWNLOAD
            # ------------------------------------------------

            name, ext = os.path.splitext(
                photo_file.name
            )

            if not ext:
                ext = ".jpg"

            random_word = (
                secrets.choice(RANDOM_WORD_LIST_A)
                +
                secrets.choice(RANDOM_WORD_LIST_B)
            )

            output_file_name = (
                name
                +
                "_"
                +
                random_word
                +
                ext
            )

            result_rgb = np.array(
                pil_image
            )

            result_cv = cv2.cvtColor(
                result_rgb,
                cv2.COLOR_RGB2BGR
            )

            if ext.lower() in [
                ".jpg",
                ".jpeg"
            ]:

                encode_success, encoded_bytes = cv2.imencode(
                    ext,
                    result_cv,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        95
                    ]
                )

                mime_type = "image/jpeg"

            else:

                encode_success, encoded_bytes = cv2.imencode(
                    ext,
                    result_cv
                )

                mime_type = "image/png"

            if encode_success:

                generated_preview = pil_image.copy()

                generated_preview.thumbnail(
                    (1600, 1600),
                    Image.Resampling.LANCZOS
                )

                st.session_state.generated_result = {
                    "pil_image": generated_preview,
                    "info": info,
                    "output_file_name": output_file_name,
                    "encoded_bytes": encoded_bytes.tobytes(),
                    "mime_type": mime_type,
                }

                st.session_state['v95_last_generated_single'] = (
                    v95_single_signature
                )

                _pyx_record_event(
                    "generate_satu_foto"
                )

                st.rerun()

            else:

                st.error(
                    "❌ Gagal encode gambar hasil."
                )

        except Exception as error:

            st.error(
                f"❌ Terjadi kesalahan: {error}"
            )


# ============================================================
# PREVIEW & HASIL
# ============================================================

with preview_col:

    st.markdown("#### 🖼️ Preview & Hasil")

    if v95_single_stale:

        st.warning(
            "⚠️ Input diubah sejak Generate terakhir. "
            "Hasil lama tidak lagi sesuai; silakan Generate ulang."
        )

    with st.container(border=True):

        single_preview(
            image_cv,
            st.session_state.generated_result,
            timestamp_text,
            generate_timestamp_with_template,
            {
                name: value
                for name, value in v95_single_params.items()
                if name != 'timestamp'
            },
            v95_single_signature,
            st.session_state.get('v95_last_generated_single'),
            uploader_version,
            source_scale=(
                max(image_cv.size) / max(width, height)
                if image_cv is not None
                else 1.0
            ),
        )

    if st.session_state.generated_result is None:

        with st.container(border=True):

            st.caption(
                "Hasil unduhan muncul setelah Generate. "
                "Live Preview di atas selalu mengikuti input saat ini."
            )

    else:

        result = st.session_state.generated_result

        if result is not None:

            with st.container(border=True):

                if not v95_single_stale:

                    st.success(
                        "🎉 **Timestamp Berhasil Digambar!** "
                        "Foto siap diunduh dengan kualitas tinggi."
                    )

                col_download, col_reset = st.columns([2, 1])

                with col_download:

                    st.download_button(
                        label=(
                            f"⬇️ DOWNLOAD FOTO "
                            f"({result['output_file_name']})"
                        ),
                        data=result["encoded_bytes"],
                        file_name=result["output_file_name"],
                        mime=result["mime_type"],
                        type="primary",
                        use_container_width=True,
                        disabled=v95_single_stale,
                    )

                with col_reset:

                    if st.button(
                        "🔄 Reset & Buat Baru",
                        type="secondary",
                        use_container_width=True
                    ):

                        reset_app()
                        st.rerun()

                if result["info"].get("auto_fit_applied"):

                    st.info(
                        "📏 **Auto-fit aktif**: salah satu baris teksnya cukup panjang, "
                        "jadi ukuran font otomatis dikecilkan sedikit supaya semua teks "
                        "tetap muat & tidak kepotong."
                    )

                with st.expander(
                    "📊 Detail Teks & Parameter Rendering",
                    expanded=False
                ):

                    info = result["info"]

                    formatted_lines_html = "<br>".join(
                        [
                            f"{index + 1}. <code>{_pyx_html_escape(str(line))}</code>"
                            for index, line in enumerate(info["lines"])
                        ]
                    )

                    st.markdown(
                        f"""
                        <div class="info-card">
                            📝 <b>Isi Timestamp ({info['line_count']} baris):</b><br>
                            {formatted_lines_html}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)

                    with m_col1:

                        st.metric(
                            "Font Size",
                            f"{info['font_size']} px"
                        )

                    with m_col2:

                        if info.get("sizing_basis") in {
                            "fixed_px",
                            "batch_lock_px"
                        }:

                            st.metric(
                                "Ukuran Dasar",
                                f"{info['initial_font_size']} px"
                            )

                        else:

                            st.metric(
                                "Ukuran Dasar",
                                f"{info['font_size_percent']:.1f}%"
                            )

                    with m_col3:

                        st.metric(
                            "Bold",
                            "Ya" if info['bold_enabled'] else "Tidak"
                        )

                    with m_col4:

                        st.metric(
                            "Jumlah Baris",
                            f"{info['line_count']}"
                        )

                    with m_col5:

                        st.metric(
                            "Margin Bawah",
                            f"{info['bottom_margin']} px"
                        )

                    st.caption(
                        f"• Font: {info['font_name']} "
                        f"| Mode: {info['bold_mode']} "
                        f"| Bold: {info.get('bold_strength_percent', 0)}% "
                        f"({info.get('bold_strength_px', 0)}px) "
                        f"| Scale Ratio: {info['scale_ratio']:.4f} "
                        f"| Outline Width: {info['outline_width']}px "
                        f"| Line Spacing: {info['line_spacing']}px "
                        f"| Letter Spacing: {info['letter_spacing']:.2f}px "
                        f"| Auto-fit: "
                        f"{'Ya' if info['auto_fit_applied'] else 'Tidak perlu'}"
                    )

                    if info.get("vertical_overflow_warning"):

                        st.warning(
                            "⚠️ Jumlah baris cukup banyak untuk ukuran saat ini, "
                            "jadi bagian atas timestamp berpotensi terlalu naik. "
                            "Kalau perlu, kecilkan ukuran timestamp atau kurangi jumlah baris."
                        )


# ============================================================
# FOOTER & CREDITS
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer-text">
        Dibuat oleh <b>Matthew Artur Panahatan Sitorus</b> & <b>Nikita Adriella Virginia Jacob</b><br>
        <span style="font-size:0.75rem; opacity:0.8;">AVHershey Simplex Medium • Gemini AI Vision OCR • OpenCV Engine</span>
    </div>
    """,
    unsafe_allow_html=True
)
