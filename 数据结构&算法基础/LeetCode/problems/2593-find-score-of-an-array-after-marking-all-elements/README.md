# 2593. 标记所有元素后数组的分数

[力扣中国站原题](https://leetcode.cn/problems/find-score-of-an-array-after-marking-all-elements/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

反复选择最小的未标记值，平局取最左，再标记它和左右邻居，求被选值之和。

## 从严格下降段的谷底向左隔项取值

从未处理区间开头找连续严格下降段。其末项必被选中，向左每隔一位也会被选。跳过末项右边被标记的一个位置，继续扫描。

## 为什么成立

下降段末项比左邻小，也比右邻小或在相等时靠左，两个邻居都不能先选中它。其他位置的操作不会直接标记它。选定末项后，剩余左段仍严格下降，可重复同一推理。

## Python 3 实现

```python
class Solution:
    def findScore(self, nums):
        i = ans = 0
        n = len(nums)
        while i < n:
            left = i
            while i + 1 < n and nums[i + 1] < nums[i]:
                i += 1
            j = i
            while j >= left:
                ans += nums[j]
                j -= 2
            i += 2
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相等时立即结束下降段以保持左侧优先。单元素段同样处理。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 排序 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
