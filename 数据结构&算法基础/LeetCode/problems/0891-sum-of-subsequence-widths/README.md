# 891. 子序列宽度之和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-subsequence-widths/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

求所有非空子序列的最大值减去最小值的总和。

## 按最左和最右下标分摊子序列宽度

排序后逐项统计作为最大值和最小值的次数。正向第 i 项可与左边任意子集搭配成为最大，反向第 i 项作为最小时的次数同样是二的 i 次方。

## 为什么成立

选取下标集合与子序列一一对应，排序不改变集合的极差。固定所选最右下标后其余左侧元素都能独立取舍，最左下标同理。把两个贡献按同一幂次合并即可。

## Python 3 实现

```python
class Solution:
    def sumSubseqWidths(self, nums):
        a = sorted(nums)
        mod = 10**9 + 7
        ans = 0
        power = 1
        for i, x in enumerate(a):
            ans = (ans + (x - a[-1 - i]) * power) % mod
            power = power * 2 % mod
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

相同值仍按下标区分，保证每个集合有唯一的左右端点。单元素子序列的正负贡献相消。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
