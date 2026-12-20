# 2167. 移除所有载有违禁货物车厢所需的最少时间

[力扣中国站原题](https://leetcode.cn/problems/minimum-time-to-remove-all-cars-containing-illegal-goods/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

一个二进制序列可以从两端删除元素，每个代价一，也可删除内部指定元素，代价二。求移除全部一的最小代价。

## 枚举整段删除的右边界，滚动维护前缀最小代价

从左向右扫描，维护只用左端删除和单点删除清空当前前缀中所有一的最小代价。遇到一时，比较单独删掉它和从左整体删到这里。余下部分假设从右端全部删掉。

## 为什么成立

最优方案由左侧整段删除、右侧整段删除和中间逐个删除一组成。固定右侧整段的起点后，前缀状态正好解决剩余问题。扫描全部边界可覆盖所有方案。

## Python 3 实现

```python
class Solution:
    def minimumTime(self, s):
        left = 0
        best = len(s)
        for i, c in enumerate(s, 1):
            if c == "1":
                left = min(left + 2, i)
            best = min(best, left + len(s) - i)
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

遇到零时前缀代价保持不变，但仍要更新总答案，因为右边需要整体删除的元素减少了。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
