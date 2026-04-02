# parser/pdf_parser.py
"""
双路 PDF 解析器。
- 可读 PDF  → pypdf
- 扫描版 PDF → PaddleOCR
- 含表格 PDF → MinerU（传入 use_mineru=True）

输出：List[{"page": int, "text": str}]
"""

import os
import tempfile
from pathlib import Path

from pypdf import PdfReader
from pdf2image import convert_from_path

READABLE_THRESHOLD = 50  # 每页平均字符数低于此值视为扫描版
POPPLER_PATH = os.path.join(os.path.expanduser("~"), "poppler", "bin")


def _extract_with_pypdf(pdf_path: str) -> list[dict]:
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"page": i + 1, "text": text.strip()})
    return pages


def _extract_with_tesseract(pdf_path: str) -> list[dict]:
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    tessdata_dir = os.path.join(os.path.expanduser("~"), "tessdata")
    images = convert_from_path(pdf_path, dpi=200, poppler_path=POPPLER_PATH)
    pages = []
    for i, img in enumerate(images):
        text = pytesseract.image_to_string(
            img, lang="chi_sim+eng",
            config=f"--tessdata-dir {tessdata_dir}"
        )
        pages.append({"page": i + 1, "text": text.strip()})
        print(f"    Tesseract OCR 第 {i+1}/{len(images)} 页完成")
    return pages


def _extract_with_paddleocr(pdf_path: str) -> list[dict]:
    """
    使用 PaddleOCR 识别扫描版 PDF。
    Windows 兼容：禁用 OneDNN，强制 CPU 模式。
    如果 PaddleOCR 因 OneDNN bug 失败，自动回退到 Tesseract。
    """
    import os
    # 禁用 OneDNN 避免 Windows 推理 bug
    os.environ["FLAGS_use_mkldnn"] = "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    try:
        from paddleocr import PaddleOCR
        ocr = PaddleOCR(use_angle_cls=True, lang="ch")
        images = convert_from_path(pdf_path, dpi=200, poppler_path=POPPLER_PATH)
        pages = []
        for i, img in enumerate(images):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                img.save(tmp.name)
                try:
                    result = ocr.ocr(tmp.name)
                except Exception as e:
                    print(f"    ⚠ 第{i+1}页 PaddleOCR 失败：{e}，跳过")
                    pages.append({"page": i + 1, "text": ""})
                    os.unlink(tmp.name)
                    continue
                os.unlink(tmp.name)

            lines = []
            if result and result[0]:
                for line in result[0]:
                    if line and len(line) >= 2 and line[1]:
                        text, conf = line[1][0], line[1][1]
                        if conf >= 0.7:  # 置信度过滤
                            lines.append(text)
            pages.append({"page": i + 1, "text": "\n".join(lines)})
            print(f"    PaddleOCR 第 {i+1}/{len(images)} 页，识别 {len(lines)} 行")
        return pages
    except Exception as e:
        print(f"  ⚠ PaddleOCR 初始化/推理失败：{e}")
        print(f"  回退到 Tesseract OCR...")
        return _extract_with_tesseract(pdf_path)


def _extract_with_mineru(pdf_path: str) -> list[dict]:
    try:
        from magic_pdf.data.data_reader_writer import FileBasedDataWriter
        from magic_pdf.data.dataset import PymuDocDataset
        from magic_pdf.model.doc_analyze_by_custom_model import doc_analyze
        from magic_pdf.config.make_content_config import DropMode, MakeMode

        output_dir = tempfile.mkdtemp()
        writer = FileBasedDataWriter(output_dir)
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()
        ds = PymuDocDataset(pdf_bytes)
        doc_analyze(ds, ocr=True)
        ds.apply(writer.write_with_make_content,
                 drop_mode=DropMode.NONE, make_mode=MakeMode.MM_MD)

        md_files = list(Path(output_dir).glob("*.md"))
        if not md_files:
            raise FileNotFoundError("MinerU 未生成输出文件")
        with open(md_files[0], "r", encoding="utf-8") as f:
            content = f.read()
        return [{"page": 1, "text": content}]
    except Exception as e:
        print(f"  MinerU 解析失败：{e}，回退到 PaddleOCR")
        return _extract_with_paddleocr(pdf_path)


def parse_pdf(pdf_path: str, use_mineru: bool = False) -> list[dict]:
    """
    主入口。自动选择解析策略。
    use_mineru=True：强制使用 MinerU（含大量表格的规范推荐）
    """
    print(f"  解析文件：{pdf_path}")
    if use_mineru:
        print("  策略：MinerU（表格优化模式）")
        return _extract_with_mineru(pdf_path)

    pages = _extract_with_pypdf(pdf_path)
    avg_chars = sum(len(p["text"]) for p in pages) / max(len(pages), 1)

    # 检测 pypdf 提取的文本是否真正可读
    # 用常见汉字作为可读性指标，排除乱码中的罕见CJK字符
    sample_text = "".join(p["text"] for p in pages[:5])
    _common_chars = "的一是不了在人有我他这中大来上个国为和年地到说时要就出会也对生能子那得于着下自之后作么经过天用"
    common_cjk = sum(1 for c in sample_text if c in _common_chars)
    is_readable = avg_chars >= READABLE_THRESHOLD and common_cjk > 10

    if is_readable:
        print(f"  策略：pypdf（平均每页 {avg_chars:.0f} 字符）")
        return pages
    else:
        print(f"  策略：Tesseract OCR（平均每页 {avg_chars:.0f} 字符，常用汉字 {common_cjk}，需OCR）")
        return _extract_with_tesseract(pdf_path)
