# 1920. 基于排列构建数组

[力扣中国站原题](https://leetcode.cn/problems/build-array-from-permutation/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

给定零到 n−1 的排列，构造第 i 项等于原数组在原下标值处的元素的新排列。

## 用商和余数在原数组同时保存新旧值

把新值乘以 n 加到原值上。读取已处理位置时取模 n 恢复其原值，全部更新后再把每项整除 n。

## 为什么成立

原值位于零到 n−1，所以编码后的余数就是原值，商恰好是待写入的新值。读取时不会因某个位置被提前改过而失去旧数据。

## Python 3 实现

```python
class Solution:
    def buildArray(self, nums):
        n = len(nums)
        for i in range(n):
            nums[i] += n * (nums[nums[i]] % n)
        for i in range(n):
            nums[i] //= n
        return nums
```

时间为 O(n)，辅助空间为 O(1)，复用数组。

## 边界与验证

长度一时唯一元素为零。编码会覆盖输入数组，题目给出的数值范围足够。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
