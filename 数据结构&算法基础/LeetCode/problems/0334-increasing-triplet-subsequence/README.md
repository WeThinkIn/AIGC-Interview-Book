# 334. 递增的三元子序列

[力扣中国站原题](https://leetcode.cn/problems/increasing-triplet-subsequence/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/increasing-triplet-subsequence/submissions/764044983/)已核对 89/89 个用例。运行时间 13 ms，击败 **91.73%**，内存 38.1 MB，击败 72.74%。 [查看同语言对比](../../官方判题.md)

判断是否存在下标递增且数值也严格递增的三个元素。

## 维护递增子序列的两个最小尾值

保存长度一和长度二的递增子序列所能达到的最小末尾。每个数尽量更新较短序列，若比两个末尾都大就已找到第三个元素。

## 为什么成立

第二个尾值被写入时总有一个更早且更小的前驱。即使后来第一个尾值改变，这个历史前驱仍然存在。任何大于第二个尾值的新数都能接在这对元素之后。

## Python 3 实现

```python
class Solution:
    def increasingTriplet(self, nums):
        first = second = float("inf")
        for x in nums:
            if x <= first:
                first = x
            elif x <= second:
                second = x
            else:
                return True
        return False
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相等的值只能替换已有尾值，不能增长序列，因此前两个判断都包含等号。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 最长上升子序列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
