# 1888. 使二进制字符串字符交替的最少反转次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-flips-to-make-the-binary-string-alternating/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

允许免费把首字符移到末尾，求使用最少的单字符翻转把二进制串变成交替串。

## 用奇偶性更新轮转后的交替匹配数

先算原串与以零开头的模式之间的差异，另一个模式的差异与它互补。把轮转看成在重复串上滑动长度 n 的窗口，偶长时移出和移入位置奇偶性相同，奇长时恰好相反。

## 为什么成立

每个轮转都对应一个窗口。只要始终对照重复串上的固定交替模式，并同时比较其互补模式，就覆盖所有目标。奇长时只有被挪走的那个字符贡献翻转，故可常数时间更新。

## Python 3 实现

```python
class Solution:
    def minFlips(self, s):
        n = len(s)
        diff = sum((c == "1") != (i % 2) for i, c in enumerate(s))
        ans = min(diff, n - diff)
        if n % 2 == 0:
            return ans
        for i, c in enumerate(s):
            diff += 1 - 2 * ((c == "1") != (i % 2))
            ans = min(ans, diff, n - diff)
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

偶长串无论轮转多少次都不会改变两种模式中的最小差异。单字符无需翻转。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
