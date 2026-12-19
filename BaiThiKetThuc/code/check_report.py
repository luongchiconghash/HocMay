"""Kiểm tra toàn vẹn cú pháp, tham chiếu, trích dẫn, ảnh và quy cách ICTU cho báo cáo LaTeX cuối kỳ."""

import re
import sys
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parents[1] / "Nhom13_bao_cao_cuoi_ky"
TEX_FILE = REPORT_DIR / "Nhom13_bao_cao_cuoi_ky.tex"
RESULTS_FILE = REPORT_DIR / "results.tex"
IMAGES_DIR = Path(__file__).resolve().parents[1] / "images"


def strip_comments(text):
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if not TEX_FILE.exists():
        print(f"LỖI: Không tìm thấy {TEX_FILE}")
        return 1

    raw = TEX_FILE.read_text(encoding="utf-8")
    clean = strip_comments(raw)
    res_raw = RESULTS_FILE.read_text(encoding="utf-8") if RESULTS_FILE.exists() else ""
    res_clean = strip_comments(res_raw)

    errors = []
    for cmd in re.findall(r"\\newcommand\{\\([^}]+)\}", res_clean):
        if not re.fullmatch("[A-Za-z]+", cmd):
            errors.append(f"Tên lệnh LaTeX không hợp lệ trong results.tex: {cmd}")


    # 1. Không còn \huongdan hay \khunghinh
    huongdan = re.findall(r"\\huongdan\{", clean)
    khunghinh = re.findall(r"\\khunghinh\{", clean)
    if huongdan:
        errors.append(f"Còn {len(huongdan)} đoạn \\huongdan chưa xóa.")
    if khunghinh:
        errors.append(f"Còn {len(khunghinh)} khung \\khunghinh chưa thay hình thật.")

    # 2. Kiểm tra tất cả \includegraphics đều tồn tại tệp thật
    inc_imgs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean)
    missing_imgs = []
    for img in inc_imgs:
        candidates = [REPORT_DIR / img, IMAGES_DIR / img, REPORT_DIR / "images" / img]
        if not any(p.exists() for p in candidates):
            missing_imgs.append(img)
    if missing_imgs:
        errors.append(f"Thiếu ảnh cho \\includegraphics: {missing_imgs}")

    # 3. Kiểm tra \label (cả label={...} trong lstlisting) và \ref khớp nhau
    labels = set(re.findall(r"\\label\{([^}]+)\}", clean)) | set(
        re.findall(r"\blabel=\{([^}]+)\}", clean)
    )
    refs = set(re.findall(r"\\(?:ref|eqref|pageref)\{([^}]+)\}", clean))
    undef_refs = sorted(refs - labels)
    if undef_refs:
        errors.append(f"Tham chiếu chưa định nghĩa (\\ref không có \\label): {undef_refs}")

    # 4. Kiểm tra \cite và \bibitem khớp 2 chiều
    bibitems = re.findall(r"\\bibitem\{([^}]+)\}", clean)
    bibitem_set = set(bibitems)
    cite_groups = re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", clean)
    cited = set()
    for grp in cite_groups:
        for key in grp.split(","):
            k = key.strip()
            if k:
                cited.add(k)
    undef_cites = sorted(cited - bibitem_set)
    uncited_bibs = sorted(bibitem_set - cited)
    if undef_cites:
        errors.append(f"Trích dẫn chưa có \\bibitem: {undef_cites}")
    if uncited_bibs:
        errors.append(f"\\bibitem chưa từng được \\cite trong bài: {uncited_bibs}")

    # 5. Kiểm tra tất cả macro kết quả dùng trong báo cáo đều có trong results.tex
    defined_cmds = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", res_clean + "\n" + clean))
    used_custom = set(re.findall(r"\\((?:Env|Eda|Mat|Mlp|Final|Base|Rf|Ada|Gbdt|Stack|Errors|CVTest|TrainTest|Best|Cal|Opt|Cost|Hgb|Top|Spearman|Kendall|Case|Age|NoAge|Occ|Table)[A-Za-z]+)\b", clean))
    missing_cmds = sorted(used_custom - defined_cmds)
    if missing_cmds:
        errors.append(f"Macro chưa định nghĩa trong results.tex: {missing_cmds}")

    # 6. Kiểm tra cân bằng môi trường \begin{...} / \end{...}
    begins = re.findall(r"\\begin\{([^}]+)\}", clean)
    ends = re.findall(r"\\end\{([^}]+)\}", clean)
    if len(begins) != len(ends):
        errors.append(f"Lệch số cặp \\begin ({len(begins)}) và \\end ({len(ends)}).")
    else:
        stack = []
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", clean):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append(env)
            else:
                if not stack or stack[-1] != env:
                    errors.append(f"Môi trường lồng sai: gặp \\end{{{env}}} khi đang mở {stack[-1] if stack else 'None'}.")
                    break
                stack.pop()

    # 7. Kiểm tra ký hiệu hàm mất mát (không dùng J(w) thay cho \mathcal{L})
    bad_j = re.findall(r"\bJ\s*\(\\mathbf\{w\}|J_\{", clean)
    if bad_j:
        errors.append(f"Phát hiện ký hiệu hàm mất mát J(...) trái quy ước CLAUDE.md: {bad_j}")

    print(f"== KIỂM TRA BÁO CÁO LATEX: {TEX_FILE.name} ==")
    print(f"   - Ảnh sử dụng       : {len(inc_imgs)} ảnh (thiếu: {len(missing_imgs)})")
    print(f"   - Nhãn / Tham chiếu : {len(labels)} \\label, {len(refs)} \\ref")
    print(f"   - Tài liệu tham khảo: {len(bibitems)} \\bibitem, {len(cited)} khóa được \\cite")
    print(f"   - Macro dữ liệu     : {len(used_custom)} macro sử dụng (thiếu: {len(missing_cmds)})")
    print(f"   - Cặp môi trường    : {len(begins)} \\begin / {len(ends)} \\end")

    if errors:
        print("== PHÁT HIỆN LỖI ==")
        for e in errors:
            print("  [FAIL]", e)
        return 1

    print("== KẾT QUẢ: PASS kiểm tra tĩnh. Cần biên dịch PDF để xác nhận bản in. ==")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
