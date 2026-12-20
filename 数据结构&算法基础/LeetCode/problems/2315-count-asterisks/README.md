# 2315. 统计星号

[力扣中国站原题](https://leetcode.cn/problems/count-asterisks/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

从左向右把竖线两两配对，统计没有被任何一对竖线夹住的星号。

## 用竖线出现次数的奇偶标记所在区域

读到竖线就切换一个布尔标记，只有在标记表示位于区间外时才对星号计数。

## 为什么成立

当前位置之前若有奇数条竖线，最近一条左边界尚未闭合。偶数条时所有前面的区间都已结束，因此标记恰好代表当前星号是否应计入。

## Python 3 实现

```python
class Solution:
    def countAsterisks(self, s):
        inside = False
        total = 0
        for c in s:
            if c == "|":
                inside = not inside
            elif c == "*" and not inside:
                total += 1
        return total
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

竖线总数为偶数，相邻两条竖线之间没有字符。完全没有竖线时所有星号都要计入。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
