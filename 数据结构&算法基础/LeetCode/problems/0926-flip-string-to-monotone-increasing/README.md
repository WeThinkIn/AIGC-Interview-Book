# 926. 将字符串翻转到单调递增

[力扣中国站原题](https://leetcode.cn/problems/flip-string-to-monotone-increasing/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

把二进制字符串变成若干零后接若干一，求最少翻转次数。

## 遇到零时决定翻转当前位还是清除前面的所有一

记录出现过的一的数量和当前前缀变成单调串的最小代价。遇到一直接接在末尾，遇到零时比较两种选法。

## 为什么成立

若最后一位保留为零，整个前缀都必须为零，代价是此前一的总数。若将它改成一，则任一最优单调前缀后都能接上这一位。

## Python 3 实现

```python
class Solution:
    def minFlipsMonoIncr(self, s):
        ones = flips = 0
        for c in s:
            if c == "1":
                ones += 1
            else:
                flips = min(flips + 1, ones)
        return flips
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

单调串允许全零或全一，无需强制两种字符都出现。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
