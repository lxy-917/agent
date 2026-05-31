import os
import tempfile
import requests
from docx import Document

try:
    import PyPDF2
except ImportError:
    PyPDF2 = None

def read_file(file_path: str) -> str:
    """
    支持的格式包括：纯文本(.txt/.md/.csv)、Word文档(.docx)、PDF文档(.pdf)。
    """
    file_path = file_path.strip()
    print(f"📄 正在尝试读取: {file_path}")
    

    # 1. 智能处理网络链接 (URL)
    if file_path.startswith("http://") or file_path.startswith("https://"):
        try:
            print(f"🌐 检测到网络链接，正在自动下载文件...")
            # 伪装成浏览器请求，防止被反爬虫拦截
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            response = requests.get(file_path, headers=headers, timeout=15)
            response.raise_for_status()
            
            # 提取 URL 的文件后缀（比如 .pdf）
            ext = os.path.splitext(file_path.split('?')[0])[1].lower()
            if not ext:
                ext = '.txt' # 如果没有后缀，默认按文本处理
                
            # 创建临时文件保存下载的内容
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
                temp_file.write(response.content)
                temp_path = temp_file.name
                
            # 💡 核心魔法：递归调用自身，去读取刚刚下载到本地的临时文件
            content = read_file(temp_path)
            
            # 读取完毕后，清理无用的临时文件
            os.remove(temp_path)
            return content
            
        except Exception as e:
            return f"❌ 下载或读取网络文件时发生错误: {e}"

    # 2. 处理本地文件
    if not os.path.exists(file_path):
        return f"❌ 错误: 本地文件 '{file_path}' 不存在。请检查路径是否正确。"
    
    try:
        ext = file_path.lower()
        
        # 📂 读取 Word 文档 (.docx)
        if ext.endswith('.docx'):
            doc = Document(file_path)
            full_text = [p.text for p in doc.paragraphs if p.text.strip()]
            return '\n'.join(full_text)
            
        # 📂 读取 PDF 文档 (.pdf)
        elif ext.endswith('.pdf'):
            if PyPDF2 is None:
                return "❌ 错误: 缺少 PyPDF2 库，无法读取 PDF。请运行 'pip install PyPDF2'。"
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                text = [page.extract_text() for page in reader.pages if page.extract_text()]
            return '\n'.join(text)
            
        # 📂 读取普通文本文件 (.txt, .md, .csv, .json, .py 等)
        else:
            # 自动尝试多种编码，防止乱码报错
            encodings = ['utf-8', 'gbk', 'latin-1']
            for enc in encodings:
                try:
                    with open(file_path, 'r', encoding=enc) as f:
                        return f.read()
                except UnicodeDecodeError:
                    continue
            return "❌ 错误: 无法解析的文件编码，或该文件不是文本文件。"
            
    except Exception as e:
        return f"❌ 读取本地文件时发生错误: {e}"


def write_file(tool_input: str) -> str:
    """
    一个将文本写入本地文件的工具。用于保存你的最终调研报告。
    格式: <文件路径>||<文件内容>
    """
    try:
        if "||" not in tool_input:
            return "错误: 输入格式不正确。必须包含 '||' 分隔符，例如：report.md||这是内容"
        
        file_path, content = tool_input.split("||", 1)
        file_path = file_path.strip()
        content = content.strip()
        
        # 检查路径中是否包含文件夹，如果没有则自动创建
        dir_name = os.path.dirname(file_path)
        if dir_name:  
            os.makedirs(dir_name, exist_ok=True)  
        
        print(f"💾 正在写入文件: {file_path}")
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"成功: 已将内容写入文件 '{file_path}'。"
    except Exception as e:
        return f"写入文件时发生错误: {e}"