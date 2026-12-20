# 456. 132 模式

[力扣中国站原题](https://leetcode.cn/problems/132-pattern/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/132-pattern/submissions/764050402/)已核对 111/111 个用例。运行时间 39 ms，击败 **96.88%**，内存 36 MB，击败 21.13%。 [查看同语言对比](../../官方判题.md)

判断是否存在 i<j<k，使第 i 个值小于第 k 个值且第 k 个值小于第 j 个值。

## 逆序维护已经配对的中间值

从右往左扫描，递减栈保存候选右侧数。当前数能作为较大值时，弹出所有更小的栈顶，最后弹出的最大值作为已有合法数对的中间值。

## 为什么成立

每个被弹出的数右侧位置满足要求，且已有更靠左的大值与它配对。只要后续逆序扫描到比这个中间值更小的元素，就得到三个顺序和大小都合法的下标。

## Python 3 实现

```python
class Solution:
    def find132pattern(self, nums):
        stack = []
        middle = float("-inf")
        for x in reversed(nums):
            if x < middle:
                return True
            while stack and stack[-1] < x:
                middle = stack.pop()
            stack.append(x)
        return False
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

所有比较都是严格不等。一个元素最多入栈和出栈各一次。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 数组 · 二分查找 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
