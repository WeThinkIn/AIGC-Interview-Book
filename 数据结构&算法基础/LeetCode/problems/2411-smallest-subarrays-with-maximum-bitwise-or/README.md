# 2411. 按位或最大的最小子数组长度

[力扣中国站原题](https://leetcode.cn/problems/smallest-subarrays-with-maximum-bitwise-or/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

对每个起点，求能达到所有该起点子数组中最大按位或的最短长度。

## 合并按位或相同的连续右端点

从右向左扫描，维护下一起点能得到的各种不同按位或值及其最早右端点。给每项并入当前数字，与只取当前元素的状态合并，去掉连续相同结果。

## 为什么成立

随着右端点向右，按位或只会增加新置位，故各不同结果依次出现且总数不超过位数加一。合并当前数后这一顺序不变，最后一个不同值就是最大值，保留的最早端点给出最短长度。

## Python 3 实现

```python
class Solution:
    def smallestSubarrays(self, nums):
        n = len(nums)
        ans = [1] * n
        states = []
        for i in range(n - 1, -1, -1):
            x = nums[i]
            cur = [(x, i)]
            for bits, end in states:
                bits |= x
                if bits != cur[-1][0]:
                    cur.append((bits, end))
            states = cur
            ans[i] = cur[-1][1] - i + 1
        return ans
```

时间为 O(nB)，B 为数值位数，辅助空间为 O(B)，不计结果数组。

## 边界与验证

全零后缀仍必须选择至少一个数。不同端点若得到相同位集，只需保存最短者。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 二分查找 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
