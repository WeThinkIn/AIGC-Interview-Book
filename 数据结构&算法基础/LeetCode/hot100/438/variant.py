class Solution:
    def findAnagrams(self, s: str, p: str) -> list[int]:
        quota = [0] * 26
        for c in p:
            quota[ord(c) - 97] += 1
        size = len(p)
        left = 0
        answer = []
        for i, c in enumerate(s, 1):
            x = ord(c) - 97
            quota[x] -= 1
            while quota[x] < 0:
                quota[ord(s[left]) - 97] += 1
                left += 1
            if i - left == size:
                answer.append(left)
        return answer
