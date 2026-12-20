# 1526. 形成目标数组的子数组最少增加次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-increments-on-subarrays-to-form-a-target-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

从全零数组出发，每次给一段连续区间加一，求得到目标数组的最少操作数。

## 只累计必须新开的区间层数

从左向右读取高度，若当前位置比前一个更高，只为多出的部分启动新操作。高度降低时终止多余区间。

## 为什么成立

前一个位置最多有其高度那么多层可以延续，新的上升部分必须独立开区间。保持所需旧区间并只在上升时新开，恰能达到这个下界。

## Python 3 实现

```python
class Solution:
    def minNumberOperations(self, target):
        total = prev = 0
        for x in target:
            if x > prev:
                total += x - prev
            prev = x
        return total
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

第一个位置左侧视为高度零。平台无需新增操作，下降也不产生额外费用。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
