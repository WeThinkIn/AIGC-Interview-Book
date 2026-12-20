# 1090. 受标签影响的最大值

[力扣中国站原题](https://leetcode.cn/problems/largest-values-from-labels/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

选择至多指定个数的元素，并限制每种标签的最多选择次数，使总价值最大。

## 按价值递减选择未达到标签额度的元素

将价值与标签配对后从大到小扫描，若该标签还有额度就选择，并更新整体与标签计数。

## 为什么成立

同一标签内保留价值最高的若干项一定不劣。每种标签超过限额的较低价值项都可忽略，剩下的元素只需按总价值选全局最高的一批。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def largestValsFromLabels(self, values, labels, numWanted, useLimit):
        used = Counter()
        ans = 0
        for v, c in sorted(zip(values, labels), reverse=True):
            if used[c] >= useLimit:
                continue
            used[c] += 1
            ans += v
            numWanted -= 1
            if not numWanted:
                break
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

价值非负，额度有余时可以继续选择。标签种类不足可能导致最终选择数量低于上限。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
