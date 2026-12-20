class Solution:
    def entityParser(self, text):
        for entity, c in (
            ("&quot;", '"'),
            ("&apos;", "'"),
            ("&gt;", ">"),
            ("&lt;", "<"),
            ("&frasl;", "/"),
            ("&amp;", "&"),
        ):
            text = text.replace(entity, c)
        return text
