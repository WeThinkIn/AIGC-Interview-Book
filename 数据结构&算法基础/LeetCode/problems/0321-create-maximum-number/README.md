# 321. 拼接最大数

[力扣中国站原题](https://leetcode.cn/problems/create-maximum-number/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/create-maximum-number/submissions/764044535/)已核对 102/102 个用例。运行时间 73 ms，击败 **98.60%**，内存 19.4 MB，击败 38.46%。 [查看同语言对比](../../官方判题.md)

在两个数字数组中选取共 k 位并穿插合并，保持各自顺序，使结果最大。

## 枚举两边取数个数，再比较剩余后缀

枚举第一个数组贡献的位数。各自用允许删除的次数控制单调栈，求固定长度的最大子序列。合并时从剩余字典序较大的一方取头部。

## 为什么成立

固定两边的贡献数时，将一侧替换成更大的子序列不会使合并结果变小。若首位相同，比较后缀能确定哪边应更早暴露较大的后续数字。枚举拆分便覆盖全部方案。

## Python 3 实现

```python
class Solution:
    def maxNumber(self, nums1, nums2, k):
        def take(nums, size):
            drop = len(nums) - size
            stack = []
            for x in nums:
                while drop and stack and stack[-1] < x:
                    stack.pop()
                    drop -= 1
                stack.append(x)
            return stack[:size]

        best = []
        for i in range(max(0, k - len(nums2)), min(k, len(nums1)) + 1):
            left = take(nums1, i)
            right = take(nums2, k - i)
            result = []
            while left and right:
                pick = left if left > right else right
                result.append(pick.pop(0))
            result.extend(left or right)
            if result > best:
                best = result
        return best
```

时间为 O(t(m+n+k²))，t 为可行拆分数，辅助空间为 O(m+n)。

## 边界与验证

相同首位时不能固定选某一边。这里直接比较列表并删除首项，合并最坏会花二次时间。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 贪心 · 数组 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
