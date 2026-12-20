# 31. 下一个排列

[中国站原题](https://leetcode.cn/problems/next-permutation/) · 技巧 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/next-permutation/submissions/764031278/)已核对 268/268 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 78.36%。 [查看同语言对比](../../官方判题.md)

原地找到字典序紧邻当前排列的下一个排列，若已经最大就回到最小排列。

## 在最靠右的可增位置做最小提升

从右向左找首个 nums[i] 小于 nums[i+1] 的位置。后缀原本非递增，从最右端找到第一个严格大于枢轴的元素并交换，最后反转整个后缀。

## 为什么成立

非递增后缀已经是其元素能组成的最大排列，所以至少要改变它之前的枢轴。选择最小的可行增量后，后缀仍非递增，将其反转为最小序列就得到了紧邻的后继。

## Python 3

```python
class Solution:
    def nextPermutation(self, nums):
        i = len(nums) - 2
        while i >= 0 and nums[i] >= nums[i + 1]:
            i -= 1
        if i >= 0:
            j = len(nums) - 1
            while nums[j] <= nums[i]:
                j -= 1
            nums[i], nums[j] = nums[j], nums[i]
        lo, hi = i + 1, len(nums) - 1
        while lo < hi:
            nums[lo], nums[hi] = nums[hi], nums[lo]
            lo += 1
            hi -= 1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

重复值必须严格比较。整段都非递增时没有枢轴，反转整个数组即可。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 颜色分类](../0075-sort-colors/README.md) · [下一题 · 寻找重复数](../0287-find-the-duplicate-number/README.md)
