# 2561. 重排水果

[力扣中国站原题](https://leetcode.cn/problems/rearranging-fruits/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

跨篮交换水果，单次代价为两个水果价格中的较小值，求让两个果篮内容相同的最低总代价。

## 把多余水果配对，比较直接交换与两次中转

统计两篮的频次差，各取绝对差的一半作为需要移走的数量。用全局最低价的两倍封顶，把待移水果排序后只累加较小的一半。

## 为什么成立

一对水果直接交换支付较小价格，也能让全局最便宜的水果中转两次并回到原篮。每对至少要付两者中较小的封顶价。两篮待移数量相同，较小一半中的任一篮都能与较大一半中另一篮一一配对，达到下界。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minCost(self, basket1, basket2):
        diff = Counter(basket1)
        diff.subtract(basket2)
        limit = 2 * min(diff)
        odd = []
        for x, d in diff.items():
            if d % 2:
                return -1
            odd.extend([min(x, limit)] * (abs(d) // 2))
        odd.sort()
        return sum(odd[: len(odd) // 2])
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

任一频次差为奇数都无法平分。两篮已经相同时待移列表为空，代价为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 排序 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
