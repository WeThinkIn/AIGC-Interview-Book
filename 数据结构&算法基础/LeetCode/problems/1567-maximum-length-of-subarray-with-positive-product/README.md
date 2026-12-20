# 1567. 乘积为正数的最长子数组长度

[力扣中国站原题](https://leetcode.cn/problems/maximum-length-of-subarray-with-positive-product/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

寻找所有乘积严格为正的连续子数组中的最长长度。

## 维护正负乘积两种最长后缀

按结尾位置分别记录乘积为正和为负的最长非空后缀。正数延伸原有符号，负数交换符号，零会让两者清空。

## 为什么成立

以当前数结尾的非零乘积只可能由前一非零后缀扩展或从当前数开始。固定符号时更长的后缀可替代更短的后缀继续扩展。

## Python 3 实现

```python
class Solution:
    def getMaxLen(self, nums):
        p = q = best = 0
        for x in nums:
            if x > 0:
                p += 1
                if q:
                    q += 1
            elif x < 0:
                p, q = (q + 1 if q else 0), p + 1
            else:
                p = q = 0
            best = max(best, p)
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

没有负后缀时，遇到负数不能凭空产生正后缀。无需真的计算乘积，避免大整数运算。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
