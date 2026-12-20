class Solution:
    def licenseKeyFormatting(self, s, k):
        text = s.replace("-", "").upper()
        head = len(text) % k
        items = [text[:head]] if head else []
        items.extend(text[i : i + k] for i in range(head, len(text), k))
        return "-".join(items)
