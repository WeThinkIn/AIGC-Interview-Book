# LCR 033. 字母异位词分组

[力扣中国站原题](https://leetcode.cn/problems/sfvd7V/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

把一组小写英文单词分成若干组，组内单词重排后相同。

## 按 26 个字母的出现次数分组

逐个统计每个字母出现的次数，把固定顺序的 26 个计数转为元组。字典用元组定位所属组，原字符串仍放在结果里。

## 为什么成立

重排只改变位置，不改变任何字母的数量。反过来，两个词若每一项计数相同，按字母表顺序重建就得到同一串。n 是单词数，L 是总字符数，g 是分组数。

## Python 3 实现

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

## 边界与验证

空字符串应落入全零组。单纯使用字符集合会把 aab 和 abb 混在一起。

本地通过 3 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
