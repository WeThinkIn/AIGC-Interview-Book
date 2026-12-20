# 2522. 将字符串分割成值不超过 K 的子字符串

[力扣中国站原题](https://leetcode.cn/problems/partition-string-into-substrings-with-values-at-most-k/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

把只含一到九的数字串切成尽量少的连续段，要求每一段对应的整数不大于 k。

## 每次截取不超过上限的最长前缀

逐位向当前段追加数字，若追加后会超上限，就在该位之前切开，从当前数字重新开始。单独一位已经超限则立即无解。

## 为什么成立

贪心第一段已经达到最长合法长度。把其他可行方案的首段扩到这个位置，后续被截短的段数值只会更小，所需段数不会增加。对剩余后缀重复此过程即可。

## Python 3 实现

```python
class Solution:
    def minimumPartition(self, s, k):
        parts = value = 0
        for ch in s:
            d = ord(ch) - 48
            if d > k:
                return -1
            if value * 10 + d > k:
                parts += 1
                value = d
            else:
                value = value * 10 + d
        return parts + 1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

恰好等于 k 时仍可保留。循环里只统计已经结束的段，最后还要计入正在构造的一段。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
