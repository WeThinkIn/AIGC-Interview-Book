# 2554. 从一个范围内选择最多整数 I

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-integers-to-choose-from-a-range-i/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

在给定范围内选尽量多的不同非禁用整数，要求总和不超过预算。

## 跳过禁用值并从最小数开始选

将禁用表放入集合。从一开始递增扫描，遇到可用数且余额足够就选入。

## 为什么成立

在个数固定时，最小的若干可用数之和最小。若连下一项都超支，就不可能找到同样多再加一项的可行集合。

## Python 3 实现

```python
class Solution:
    def maxCount(self, banned, n, maxSum):
        ban = set(banned)
        ans = 0
        for x in range(1, n + 1):
            if x > maxSum:
                break
            if x not in ban:
                ans += 1
                maxSum -= x
        return ans
```

时间为 O(n+b) 期望时间，b 为禁用表长度，辅助空间为 O(b)。

## 边界与验证

禁用表可重复或超出范围，集合查找可以统一处理。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
