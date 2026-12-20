# 665. 非递减数列

[力扣中国站原题](https://leetcode.cn/problems/non-decreasing-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/non-decreasing-array/submissions/764151938/)已核对 335/335 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.4 MB，击败 28.08%。 [查看同语言对比](../../官方判题.md)

判断修改至多一个值能否使数组非递减。

## 只在第一次下降处调整有效末值

用一个变量表示处理过的前缀的有效末值。遇到下降时优先降低前一个数，若更前面的数仍比当前数大，只能把当前数抬高。

## 为什么成立

第一次下降必须改相邻两项中的一项。能降低前一个数时这样做留下了更小的末值，对后续约束最弱。不能降低时抬高当前数是唯一选择。之后再次下降必然无法只改一项。

## Python 3 实现

```python
class Solution:
    def checkPossibility(self, nums):
        changed = False
        prev = nums[0]
        for i in range(1, len(nums)):
            x = nums[i]
            if x >= prev:
                prev = x
                continue
            if changed:
                return False
            changed = True
            if i == 1 or nums[i - 2] <= x:
                prev = x
        return True
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

无需修改输入。用于比较的前两项仅在第一次处理下降时读取，那之前没有做过调整。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
