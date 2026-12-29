from langchain_text_splitters import MarkdownHeaderTextSplitter

_HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]

header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )

with open('data/raw/sample_docs/helix_ai_acquisition.md','r',encoding='utf-8') as doc:
    markdown_text = doc.read()
chunks = header_splitter.split_text(markdown_text)

for id, chunk in enumerate(chunks):
    print(f"chunk_id {id+1}")
    print(chunk)
    print("-"*10)