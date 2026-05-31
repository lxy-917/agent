import requests
from bs4 import BeautifulSoup

def fetch_web_content(url: str) -> str:
    """
    一个网页内容抓取工具。
    当你需要深入阅读某个特定网页的完整内容时，使用此工具。
    输入必须是一个合法的 URL 链接（http:// 或 https:// 开头）。
    """
    print(f"🕸️ 正在抓取网页全文: {url}")
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1"
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        response.encoding = response.apparent_encoding or 'utf-8'

        soup = BeautifulSoup(response.text, 'html.parser')

        # 清理无用标签
        for tag in soup(["script", "style", "nav", "footer", "aside", "header"]):
            tag.decompose()

        text = soup.get_text(separator='\n')
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        cleaned_text = '\n'.join(chunk for chunk in chunks if chunk)

        max_length = 6000
        if len(cleaned_text) > max_length:
            return cleaned_text[:max_length] + "\n...[由于长度限制，后续内容已截断]..."
        
        return cleaned_text if cleaned_text else "网页提取成功，但未找到有效的文本内容。"

    except requests.exceptions.RequestException as e:
         return f"请求网页时发生错误: {e}"
    except Exception as e:
        return f"解析网页 {url} 时发生未知错误: {e}"