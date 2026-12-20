# 1224. 最大相等频率

[力扣中国站原题](https://leetcode.cn/problems/maximum-equal-frequency/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

寻找最长前缀，使恰好删掉一个元素后剩余各值的出现次数相同。

## 用频次的频次验证一次删除的三种情况

同时维护每个值的频次和每种频次对应的值数，记录最大频次。依次判断是否全为一次、是否仅有一个单次值、是否仅有一个值多出现一次。

## 为什么成立

删除后若某种数消失，删前只能有一个单次例外，或全部为单次。若它仍保留，则原来它应比其他值恰好多一次。用各频次组的总贡献核对前缀长度，能排除其他异常频次。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def maxEqualFreq(self, nums):
        freq = defaultdict(int)
        counts = [0] * (len(nums) + 1)
        mx = ans = 0
        for i, x in enumerate(nums, 1):
            old = freq[x]
            if old:
                counts[old] -= 1
            freq[x] = old + 1
            counts[old + 1] += 1
            if old + 1 > mx:
                mx = old + 1
            if (
                mx == 1
                or counts[1] == 1
                and counts[mx] * mx + 1 == i
                or counts[mx] == 1
                and counts[mx - 1] * (mx - 1) + mx == i
            ):
                ans = i
        return ans
```

时间为 期望 O(n)，辅助空间为 O(n)。

## 边界与验证

单一数值重复多次也能删除一次使余下等频。删除后为空同样合法。

本地通过 2 组公开输入和 1157 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
