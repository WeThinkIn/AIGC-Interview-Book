class Solution:
    def countSubstrings(self, s):
        text = "|" + "|".join(s) + "|"
        radius = [0] * len(text)
        center = right = answer = 0
        for i in range(len(text)):
            r = min(right - i, radius[2 * center - i]) if i < right else 0
            while (
                i > r and i + r + 1 < len(text) and text[i - r - 1] == text[i + r + 1]
            ):
                r += 1
            radius[i] = r
            if i + r > right:
                center, right = i, i + r
            answer += (r + 1) // 2
        return answer
