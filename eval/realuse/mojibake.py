import re
MARK = re.compile(r"(Ã[\x80-\xbf©¨ª«¡¢£¤¥¦§®¯°±²³´µ¶·¸¹º»¼½¾¿]|Â[\xa0-\xbf]|Ä[\x80-\x9f\x99\x85\x87\x98]|Ĺ[\x80-\xbf‚ş]|Ä[\u0080-˿]|Ă[łó]|Ĺş|Ĺ‚|Ĺ›|Ăł|Ä™|Ä…|Ĺ„|Ĺ›|Ĺź|Ä‡|Ä\u0099)")
def fix(t):
    if not MARK.search(t):
        return t
    for enc in ("cp1250", "cp1252", "latin-1", "iso-8859-2"):
        try:
            u = t.encode(enc).decode("utf-8")
            if not MARK.search(u):
                return u
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return None   # broken and not repairable
