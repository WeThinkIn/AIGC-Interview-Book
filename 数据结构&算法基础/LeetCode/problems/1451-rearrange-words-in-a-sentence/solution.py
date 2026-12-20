class Solution:
    def arrangeWords(self, text):
        return " ".join(sorted(text.lower().split(), key=len)).capitalize()
