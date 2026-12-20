class Solution:
    def fullJustify(self, words: list[str], maxWidth: int) -> list[str]:
        lines = []
        i = 0
        while i < len(words):
            letters = len(words[i])
            j = i + 1
            while j < len(words) and letters + j - i + len(words[j]) <= maxWidth:
                letters += len(words[j])
                j += 1
            gaps = j - i - 1
            if not gaps or j == len(words):
                line = " ".join(words[i:j]).ljust(maxWidth)
            else:
                width, extra = divmod(maxWidth - letters, gaps)
                parts = [words[i]]
                for gap in range(gaps):
                    parts.append(" " * (width + (gap < extra)))
                    parts.append(words[i + gap + 1])
                line = "".join(parts)
            lines.append(line)
            i = j
        return lines
