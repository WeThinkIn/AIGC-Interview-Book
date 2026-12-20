class Solution:
    def wordBreak(self, s, wordDict):
        root = {}
        for word in wordDict:
            node = root
            for ch in word:
                node = node.setdefault(ch, {})
            node[None] = True
        possible = bytearray(len(s) + 1)
        possible[0] = 1
        for i in range(len(s)):
            if not possible[i]:
                continue
            node = root
            for j in range(i, len(s)):
                node = node.get(s[j])
                if node is None:
                    break
                if None in node:
                    if j + 1 == len(s):
                        return True
                    possible[j + 1] = 1
        return bool(possible[-1])
