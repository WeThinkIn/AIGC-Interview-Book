# 2366. 将数组排序的最少替换次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-replacements-to-sort-the-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

一次可把一个数换成两个和相同的数，求使整个序列非递减所需的最少操作数。

## 从右向左用最少份数均匀拆分

从右向左记录后缀最小值作为前一项的上界。把当前值按上界向上整除求至少需要几份，再把数值均匀分给这些份，较小份排在前面。

## 为什么成立

每份都不能超过后缀首项，故份数有明确下界。取最少份并均分，最小份达到这个份数下的最大可能值。用更多份既增加当前操作数，也无法为左边提供更宽松的上界。

## Python 3 实现

```python
class Solution:
    def minimumReplacement(self, nums):
        bound = nums[-1]
        ans = 0
        for i in range(len(nums) - 2, -1, -1):
            x = nums[i]
            count = (x + bound - 1) // bound
            ans += count - 1
            bound = x // count
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

拆成 t 份需要 t−1 次操作。已经不超过上界时份数为一，新上界仍应更新为当前值。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
