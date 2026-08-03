"""FundusSeg 代码 PDF 生成脚本。将所有 .cs / .xaml / .py 源码合并为一个 PDF。"""
import os, sys
from fpdf import FPDF

project_root = r"E:\FundusSeg"
output_pdf = r"E:\软著\FundusSeg_代码.pdf"

# 注册中文字体（微软雅黑，用于标题/文件名）
ZH_FONT = "MSYH"
FONT_DIR = r"C:\Windows\Fonts"

# 收集所有源码文件
extensions = (".cs", ".xaml", ".py", ".csproj")
exclude_dirs = {"obj", "bin", ".git", ".workbuddy", "__pycache__", "_converted",
                "node_modules", "outputs", "assets", "scripts", "logs", "MyApp.BatchRepro", "MyApp.AvRepro", "_previews"}

files = []
for root, dirs, filenames in os.walk(project_root):
    dirs[:] = [d for d in dirs if d not in exclude_dirs and not d.startswith(".")]
    for fn in filenames:
        if fn.endswith(extensions) and not fn.startswith("."):
            files.append(os.path.join(root, fn))

files.sort()
print(f"Found {len(files)} source files")

class CodePDF(FPDF):
    def header(self):
        self.set_font(ZH_FONT, "B", 9)
        self.cell(0, 5, "FundusSeg 眼底影像分析工具 — 源代码", align="C")
        self.ln(6)

    def footer(self):
        self.set_y(-12)
        self.set_font(ZH_FONT, "", 7)
        self.cell(0, 8, f"第 {self.page_no()} 页", align="C")

pdf = CodePDF()
pdf.add_font(ZH_FONT, "", os.path.join(FONT_DIR, "msyh.ttc"), uni=True)
pdf.add_font(ZH_FONT, "B", os.path.join(FONT_DIR, "msyhbd.ttf"), uni=True)
pdf.set_auto_page_break(auto=True, margin=15)

for i, fpath in enumerate(files):
    rel = os.path.relpath(fpath, project_root)

    # 读取文件内容
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            content = f.read()
    except UnicodeDecodeError:
        try:
            with open(fpath, "r", encoding="gbk") as f:
                content = f.read()
        except Exception:
            content = "[无法读取此文件]"

    # 文件标题页
    pdf.add_page()
    pdf.set_font(ZH_FONT, "B", 11)
    pdf.multi_cell(0, 7, f"文件: {rel}")
    pdf.set_font(ZH_FONT, "", 9)
    pdf.cell(0, 5, f"路径: {fpath}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5, f"大小: {len(content)} 字符, {content.count(chr(10))+1} 行", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # 代码内容（使用中文字体以支持中文注释）
    pdf.set_font(ZH_FONT, "", 7.5)
    lines = content.split("\n")
    for line_num, line in enumerate(lines, 1):
        # 替换特殊字符
        line = line.replace("\t", "    ").rstrip()
        if not line:
            line = " "
        # 截断过长行
        if len(line) > 150:
            line = line[:147] + "..."
        pdf.set_font(ZH_FONT, "", 7)
        pdf.cell(12, 4, str(line_num), new_x="RIGHT", new_y="TOP")
        pdf.cell(0, 4, line, new_x="LMARGIN", new_y="NEXT")

    sys.stdout.write(f"\r[{i+1}/{len(files)}] {rel}")

pdf.output(output_pdf)
print(f"\n\nPDF 已生成: {output_pdf}")
print(f"共 {len(files)} 个文件, {pdf.page_no()} 页")
