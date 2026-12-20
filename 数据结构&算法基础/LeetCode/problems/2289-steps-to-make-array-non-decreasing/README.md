# 2289. 使数组按非递减顺序排列

[力扣中国站原题](https://leetcode.cn/problems/steps-to-make-array-non-decreasing/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每轮同时删除所有小于左邻居的元素，求变成非递减数组需要多少轮。

## 单调递减栈计算每个元素的删除轮次

栈中保存严格递减的元素值及其被删除的轮次。读入新数时，弹出所有不大于它的值并记录最大轮次。若左边还存在更大值，新数在这些阻挡全部消失的下一轮删除。

## 为什么成立

不大于当前数的左邻居不会直接删掉它，只会阻挡更大值。弹出的每一项已经包含它之前消除阻挡的等待时间，取最大值就能确定最后一层阻挡的消失轮次。若栈被清空，当前值是前缀最大值，永远不会被删除。

## Python 3 实现

```python
class Solution:
    def totalSteps(self, nums):
        stack = []
        ans = 0
        for x in nums:
            rounds = 0
            while stack and stack[-1][0] <= x:
                rounds = max(rounds, stack.pop()[1])
            if stack:
                rounds += 1
                ans = max(ans, rounds)
            else:
                rounds = 0
            stack.append((x, rounds))
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

相等元素也应弹出，因为它们不会互相删除。没有更大前驱时轮次重置为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 链表 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
