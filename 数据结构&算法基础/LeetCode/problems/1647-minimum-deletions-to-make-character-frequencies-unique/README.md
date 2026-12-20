# 1647. 字符频次唯一的最小删除次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-deletions-to-make-character-frequencies-unique/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

删除尽量少的字符，让仍出现的各字母拥有互不相同的频次。

## 按原频次降序保留最大的可用频次

原频次从大到小处理，每项尽量保留到前一项最终频次减一，若已无正频次可用就删除全部。

## 为什么成立

较大原频次可以承接任何较小原频次允许的保留量，故最优保留量可按原频次顺序非递增排列。当前保留越多，下一项可选上界也越大，逐步取最大不会妨碍后续。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minDeletions(self, s):
        counts = sorted(Counter(s).values(), reverse=True)
        cap = len(s)
        removed = 0
        for f in counts:
            keep = min(f, cap)
            removed += f - keep
            cap = max(0, keep - 1)
        return removed
```

时间为 O(n+u log u)，u 为不同字母数，辅助空间为 O(u)。

## 边界与验证

被删完的字母不再参与唯一性要求，多项保留量都可为零。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
