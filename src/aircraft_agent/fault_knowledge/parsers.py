"""Local structural parsing. No network, external scripts, or semantic guessing."""
import re
from html.parser import HTMLParser
from urllib.parse import urljoin,urlsplit
from aircraft_agent.knowledge.ingestion import parse_document


def heading_path(stack,level,title):
    while stack and stack[-1][0]>=level:stack.pop()
    stack.append((level,title))


def markdown(text):
    lines=text.splitlines();stack=[];units=[];buffer=[];begin=1;fence=None;code=False
    def flush():
        nonlocal buffer
        if buffer:
            units.append(dict(text='\n'.join(buffer),section=' / '.join(x[1] for x in stack),headings=[dict(level=x[0],title=x[1]) for x in stack],page=None,kind='code' if code else 'paragraph',locator=dict(line_start=begin,line_end=begin+len(buffer)-1),links=[]))
            buffer=[]
    i=0
    while i<len(lines):
        line=lines[i];mark=re.match(r'^\s{0,3}(`{3,}|~{3,})',line)
        if fence:
            buffer.append(line)
            if mark and mark[1][0]==fence[0] and len(mark[1])>=len(fence):flush();fence=None;code=False
            i+=1;continue
        if mark:
            flush();begin=i+1;buffer=[line];fence=mark[1];code=True;i+=1;continue
        h=re.match(r'^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$',line)
        setext=i+1<len(lines) and re.fullmatch(r' {0,3}(=+|-+)\s*',lines[i+1]) and line.strip()
        if h or setext:
            flush();level=len(h[1]) if h else (1 if lines[i+1].lstrip().startswith('=') else 2)
            heading_path(stack,level,h[2] if h else line.strip());i+=1 if h else 2;continue
        if not line.strip():flush()
        else:
            if not buffer:begin=i+1
            buffer.append(line)
        i+=1
    flush();return units


class StructuralHTML(HTMLParser):
    def __init__(self,url):
        super().__init__(convert_charrefs=True)
        self.url=url or '';self.units=[];self.stack=[];self.buffer=[];self.links=[];self.hidden=[];self.heading=None;self.kind='paragraph';self.start=(1,0);self.in_title=False;self.title=''
    def flush(self):
        text=''.join(self.buffer)
        if text.strip():
            self.units.append(dict(text=text,section=' / '.join(x[1] for x in self.stack),headings=[dict(level=x[0],title=x[1]) for x in self.stack],page=None,kind=self.kind,locator=dict(line_start=self.start[0],column_start=self.start[1]),links=self.links))
        self.buffer=[];self.links=[]
    def handle_starttag(self,tag,attrs):
        if self.hidden:
            if tag in ('script','style'):self.hidden.append(tag)
            return
        if tag in ('script','style'):self.hidden.append(tag);return
        if tag=='title':self.in_title=True;return
        if re.fullmatch('h[1-6]',tag):self.flush();self.heading=int(tag[1]);return
        if tag in ('p','li','pre','blockquote','div','tr'):
            self.flush();self.kind='code' if tag=='pre' else tag;self.start=self.getpos()
        if tag=='br':self.buffer.append('\n')
        if tag=='a':
            href=dict(attrs).get('href','');resolved=urljoin(self.url,href)
            self.links.append(dict(href=href,url=resolved if urlsplit(resolved).scheme in ('http','https') else None,source_url=self.url,source_line=self.getpos()[0]))
    def handle_endtag(self,tag):
        if self.hidden:
            if tag==self.hidden[-1]:self.hidden.pop()
            return
        if tag=='title':self.in_title=False;return
        if re.fullmatch('h[1-6]',tag) and self.heading:
            heading_path(self.stack,self.heading,''.join(self.buffer).strip());self.buffer=[];self.links=[];self.heading=None;return
        if tag in ('p','li','pre','blockquote','div','tr'):self.flush()
    def handle_data(self,data):
        if self.hidden:return
        if self.in_title:self.title+=data
        else:self.buffer.append(data)


def parse(path,source_url):
    suffix=path.suffix.lower()
    if suffix=='.pdf':
        units=[]
        for page in parse_document(path):
            # Paragraph boundaries stay within the original physical page.
            parts=list(re.finditer(r'\S[\s\S]*?(?=\n\s*\n|\Z)',page['text']))
            if not parts:
                units.append(dict(text='',section=page['section'],page=page['page'],kind='empty_page',locator=dict(page=page['page'],char_start=0,char_end=0),links=[]))
            for match in parts:
                units.append(dict(text=match[0],section=page['section'],page=page['page'],kind='paragraph',locator=dict(page=page['page'],char_start=match.start(),char_end=match.end()),links=[]))
        return units,None
    text=path.read_text(encoding='utf-8-sig',errors='strict')
    if '\x00' in text:raise ValueError('binary text input')
    if suffix in ('.md','.markdown'):return markdown(text),None
    if suffix in ('.html','.htm'):
        parser=StructuralHTML(source_url);parser.feed(text);parser.close();parser.flush()
        if parser.hidden or parser.heading:raise ValueError('unterminated HTML structural element')
        return parser.units,parser.title.strip() or None
    raise ValueError('unsupported document format')
