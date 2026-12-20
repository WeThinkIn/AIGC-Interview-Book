# 2275. 按位与结果大于零的最长组合

[力扣中国站原题](https://leetcode.cn/problems/largest-combination-with-bitwise-and-greater-than-zero/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

从正整数数组中挑出若干元素，使它们的按位与非零，求最多可挑多少个。

## 按二进制位统计能同时保留的元素数

依次检查所有可能出现的二进制位，统计每位为一的元素数，返回最大的计数。

## 为什么成立

按位与非零说明存在一个所有入选数都置一的公共位，因此方案大小不超过该位的计数。反过来把这一位为一的全部元素都选上必然可行。

## Python 3 实现

```python
class Solution:
    def largestCombination(self, candidates):
        return max(
            sum((x >> i) & 1 for x in candidates)
            for i in range(max(candidates).bit_length())
        )
```

时间为 O(n log(U+1))，U 为最大元素，辅助空间为 O(1)。

## 边界与验证

重复的数字属于不同候选，要分别计数。题目保证至少有一个正整数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
