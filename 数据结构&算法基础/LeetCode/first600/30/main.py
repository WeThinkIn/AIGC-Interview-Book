from collections import Counter


class Solution:
    def findSubstring(self, s: str, words: list[str]) -> list[int]:
        size, width = len(words), len(words[0])
        limit = len(s) - size * width
        if limit < 0:
            return []
        target = Counter(words)
        result = []
        for base in range(min(width, limit + 1)):
            used = {}
            left = base
            for pos in range(base, len(s) - width + 1, width):
                word = s[pos : pos + width]
                if word not in target:
                    used.clear()
                    left = pos + width
                    continue
                used[word] = used.get(word, 0) + 1
                while used[word] > target[word]:
                    front = s[left : left + width]
                    used[front] -= 1
                    left += width
                if pos + width - left == size * width:
                    result.append(left)
        return result
