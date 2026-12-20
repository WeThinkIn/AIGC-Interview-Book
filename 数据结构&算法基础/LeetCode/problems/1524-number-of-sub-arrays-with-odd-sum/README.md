# 1524. 和为奇数的子数组数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-sub-arrays-with-odd-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

求和为奇数的连续子数组个数。

## 统计奇偶性不同的前缀对

扫描得到奇数前缀的数量。前缀总数包含空前缀，因此可推算偶数前缀数量，最后把两者相乘。

## 为什么成立

区间和等于两个前缀之差。任取奇偶不同的前缀各一个，按位置先后安排就唯一对应一个奇数和区间，反之亦然。

## Python 3 实现

```python
class Solution:
    def numOfSubarrays(self, arr):
        odd = 0
        p = 0
        for x in arr:
            p ^= x & 1
            odd += p
        return odd * (len(arr) + 1 - odd) % 1000000007
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

空前缀为偶数，必须计入总数。所有输入均为偶数时乘积自然为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 动态规划 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
