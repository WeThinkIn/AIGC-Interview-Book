# 1827. 最少操作使数组递增

[力扣中国站原题](https://leetcode.cn/problems/minimum-operations-to-make-the-array-increasing/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

每次可将任意元素加一，求把正整数数组变成严格递增所需的最少操作次数。

## 逐项选择满足严格递增的最小新值

从左到右，将每项设为原值与前一项新值加一中的较大者，累加新旧差额。

## 为什么成立

当前项不能减小，也必须比前一项至少大一。选择允许的最小值既让本项代价最小，也给后面留下最宽松的下界，逐项选择就得到全局最小和。

## Python 3 实现

```python
class Solution:
    def minOperations(self, nums):
        last = ans = 0
        for x in nums:
            last = max(x, last + 1)
            ans += last - x
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

首项为正，可令它的虚拟前驱为零。重复值也需要严格递增。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
