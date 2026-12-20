# 1018. 可被 5 整除的二进制前缀

[力扣中国站原题](https://leetcode.cn/problems/binary-prefix-divisible-by-5/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

对二进制数组的每个非空前缀，判断其对应整数是否能被五整除。

## 滚动更新二进制前缀的模五余数

从左向右读入一位，当前前缀等于上个前缀乘二再加新位，更新时只保留余数。

## 为什么成立

乘法和加法均可先取模，余数足以决定下一条结果，无需保存完整的大整数。

## Python 3 实现

```python
class Solution:
    def prefixesDivBy5(self, nums):
        r = 0
        ans = []
        for bit in nums:
            r = (r * 2 + bit) % 5
            ans.append(r == 0)
        return ans
```

时间为 O(n)，辅助空间为 O(1)，不含输出。

## 边界与验证

前导零不影响结果。全零前缀对应零，可以被五整除。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
