class Solution:
    def reorderSpaces(self, text):
        words = text.split()
        spaces = text.count(" ")
        gap, tail = divmod(spaces, len(words) - 1) if len(words) > 1 else (0, spaces)
        return (" " * gap).join(words) + " " * tail
