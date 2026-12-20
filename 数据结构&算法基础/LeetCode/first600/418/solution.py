class Solution:
    def wordsTyping(self, sentence, rows, cols):
        s = " ".join(sentence) + " "
        n = len(s)
        steps = {}
        p = 0
        for _ in range(rows):
            start = p % n
            if start not in steps:
                j = start + cols
                if s[j % n] == " ":
                    j += 1
                else:
                    while j > start and s[(j - 1) % n] != " ":
                        j -= 1
                steps[start] = j - start
            p += steps[start]
        return p // n
