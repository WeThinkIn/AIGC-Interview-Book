# 49. 字母异位词分组

[中国站原题](https://leetcode.cn/problems/group-anagrams/) · 哈希 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比相同，内存击败百分比更高。[本题判题记录](https://leetcode.cn/problems/group-anagrams/submissions/764031453/)已核对 130/130 个用例。运行时间 16 ms，击败 **31.84%**，内存 21.5 MB，击败 91.40%。 [查看同语言对比](../../官方判题.md)

把一组小写英文单词分成若干组，组内单词重排后相同。

## 按 26 个字母的出现次数分组

逐个统计每个字母出现的次数，把固定顺序的 26 个计数转为元组。字典用元组定位所属组，原字符串仍放在结果里。

## 为什么成立

重排只改变位置，不改变任何字母的数量。反过来，两个词若每一项计数相同，按字母表顺序重建就得到同一串。n 是单词数，L 是总字符数，g 是分组数。

## Python 3

```python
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
```

时间为 O(L + 26n) 期望，辅助空间为 O(26g + n)。

## 对照实现 · 用排序后的短字符串作键

调用内建排序把每个词转换为唯一的有序字母串，使用这个串作字典键。短词可以减少逐字符执行 Python 指令的开销。

两个词的有序表示相同，当且仅当每个字母出现的次数都相同。空字符串也有唯一的表示。

时间为 O(∑ Lᵢ log(Lᵢ+1)+n)，辅助空间为 O(n+∑ Lᵢ)。Lᵢ 是第 i 个词的长度。排序的渐近代价高于固定字母表计数，实测快慢与词长分布有关。

```python
from collections import defaultdict


class Solution:
    def groupAnagrams(self, strs):
        groups = defaultdict(list)
        for word in strs:
            groups["".join(sorted(word))].append(word)
        return list(groups.values())
```

## 边界与验证

空字符串应落入全零组。单纯使用字符集合会把 aab 和 abb 混在一起。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 两数之和](../0001-two-sum/README.md) · [下一题 · 最长连续序列](../0128-longest-consecutive-sequence/README.md)
