# 2186. 制造字母异位词的最小步骤数 II

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-steps-to-make-two-strings-anagram-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

只能向两个字符串中追加字符，求让它们变为字母异位词所需的最少追加次数。

## 把各字母出现次数的绝对差相加

用计数表统计第一个字符串，再依次减掉第二个字符串中的字符次数。对每一项取绝对值并求和。

## 为什么成立

每种字符至少要在较少的一侧补到较多一侧的次数。不同字符互不影响，分别做到这个下界后两个频数表就完全相同。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minSteps(self, s, t):
        diff = Counter(s)
        diff.subtract(t)
        return sum(map(abs, diff.values()))
```

时间为 O(m+n)，辅助空间为 O(σ)。

## 边界与验证

Counter 的普通减法会删除非正项，丢失另一侧需要补齐的数目。subtract 保留负值。σ 为字母表大小。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
