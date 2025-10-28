import re
def clean_text(s):
    if not isinstance(s, str):
        return ''
    s = s.strip()
    s = re.sub(r'https?://\S+', ' ', s)
    s = re.sub(r'[^\x00-\x7F]', ' ', s)  # remove unicode oddities
    s = re.sub(r'\s+', ' ', s)
    return s
