from collections import defaultdict


class Solution:
    def groupAnagrams(self, strs: list[str]) -> list[list[str]]:
        groups = defaultdict(list)
        for word in strs:
            # 题面限定小写英文字母，字符频次唯一决定分组。
            freq = [0] * 26
            for ch in word:
                freq[ord(ch) - 97] += 1
            groups[tuple(freq)].append(word)
        return list(groups.values())
