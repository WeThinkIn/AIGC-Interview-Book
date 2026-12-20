# 975. 奇偶跳

[力扣中国站原题](https://leetcode.cn/problems/odd-even-jump/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

奇数跳取右侧不小于当前值的最小值，偶数跳取右侧不大于当前值的最大值，求可达末尾的起点数。

## 用稳定排序和单调栈确定两种跳跃

按值升序和降序分别稳定排序下标，用递减下标栈找出每个位置在排序序列中第一个更大的下标。再从右向左递推两种起跳状态。

## 为什么成立

在按值排列的序列中，第一个位于当前下标右侧的元素正好具有最优可跳值，相同值依靠稳定排序优先下标小者。每次跳跃之后，下一跳的类型切换。

## Python 3 实现

```python
class Solution:
    def oddEvenJumps(self, arr):
        n = len(arr)

        def targets(order):
            ans = [n] * n
            stack = []
            for j in order:
                while stack and stack[-1] < j:
                    ans[stack.pop()] = j
                stack.append(j)
            return ans

        up = targets(sorted(range(n), key=arr.__getitem__))
        down = targets(sorted(range(n), key=arr.__getitem__, reverse=True))
        odd = bytearray(n + 1)
        even = bytearray(n + 1)
        odd[n - 1] = even[n - 1] = 1
        for i in range(n - 2, -1, -1):
            odd[i] = even[up[i]]
            even[i] = odd[down[i]]
        return sum(odd)
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

末尾两种状态都可达。找不到后继时指向额外的不可达位置，避免误用负下标。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 动态规划 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
