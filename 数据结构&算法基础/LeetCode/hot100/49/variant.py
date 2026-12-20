class Solution:
    def groupAnagrams(self, strs: list[str]) -> list[list[str]]:
        width = max(map(len, strs), default=0).bit_length() or 1
        weights = {chr(i + 97): 1 << (i * width) for i in range(26)}
        value = weights.__getitem__
        groups = {}
        for word in strs:
            key = sum(map(value, word))
            groups.setdefault(key, []).append(word)
        return list(groups.values())
