# 2091. 从数组中移除最大值和最小值

[力扣中国站原题](https://leetcode.cn/problems/removing-minimum-and-maximum-from-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

数组元素互异，每次只能删除首项或末项，求同时移除最大值和最小值所需的最少次数。

## 只比较从左、从右和两头分别删除三种情况

找到两个极值下标并按先后记为 i、j。比较从左删到 j、从右删到 i，以及左删到 i 同时右删到 j 三种总次数。

## 为什么成立

任何删除过程最终都删掉一个前缀和一个后缀。两目标若由同一侧删掉，次数至少达到较远位置，若由不同侧删掉，各达到较近位置即可。三种上界均能取到。

## Python 3 实现

```python
class Solution:
    def minimumDeletions(self, nums):
        n = len(nums)
        i, j = nums.index(min(nums)), nums.index(max(nums))
        if i > j:
            i, j = j, i
        return min(j + 1, n - i, i + 1 + n - j)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

长度一时两个极值在同一位置，只需要一次操作。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
