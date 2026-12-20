# 477. 汉明距离总和

[力扣中国站原题](https://leetcode.cn/problems/total-hamming-distance/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/total-hamming-distance/submissions/764051522/)已核对 46/46 个用例。运行时间 145 ms，击败 **73.98%**，内存 20.4 MB，击败 82.93%。 [查看同语言对比](../../官方判题.md)

求数组中所有无序整数对之间汉明距离的总和。

## 对每一位分别统计不同的数对

按二进制位分开处理。每一位先统计值为一的元素数目，再乘以值为零的元素数目，累加各位贡献。

## 为什么成立

任意数对在某一位上不同，等价于从这一位的一组和零组各选一个元素。乘积已经对每个无序对准确计数一次。

## Python 3 实现

```python
class Solution:
    def totalHammingDistance(self, nums):
        n = len(nums)
        ans = 0
        for i in range(max(nums).bit_length()):
            ones = sum((x >> i) & 1 for x in nums)
            ans += ones * (n - ones)
        return ans
```

时间为 O(wn)，w 为最大有效位宽，辅助空间为 O(1)。

## 边界与验证

无需再乘二或除二。全为零时没有有效位，答案直接为零。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
