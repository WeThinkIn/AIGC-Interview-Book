class Solution:
    def longestPalindrome(self, s):
        # 题面只有字母和数字，哨兵与这些字符互不相同。
        text = "^#" + "#".join(s) + "#$"
        radii = [0] * len(text)
        center = right = best = start = 0
        for i in range(1, len(text) - 1):
            if i < right:
                radii[i] = min(right - i, radii[2 * center - i])
            while text[i - radii[i] - 1] == text[i + radii[i] + 1]:
                radii[i] += 1
            if i + radii[i] > right:
                center, right = i, i + radii[i]
            if radii[i] > best:
                best = radii[i]
                start = (i - best) // 2
        return s[start : start + best]
