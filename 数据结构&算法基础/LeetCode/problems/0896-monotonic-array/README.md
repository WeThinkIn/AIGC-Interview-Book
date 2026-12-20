# 896. 单调数列

[力扣中国站原题](https://leetcode.cn/problems/monotonic-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

判断数组是否单调不减或单调不增。

## 检测是否同时存在严格上升和下降

逐项检查相邻关系，记录是否见过严格上升和严格下降。两者都出现时提前结束。

## 为什么成立

没有严格下降就处处非递减，没有严格上升就处处非递增。两者同时存在才会排除全部单调方向。

## Python 3 实现

```python
class Solution:
    def isMonotonic(self, nums):
        up = down = False
        for i in range(1, len(nums)):
            if nums[i] > nums[i - 1]:
                up = True
            elif nums[i] < nums[i - 1]:
                down = True
            if up and down:
                return False
        return True
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相等的相邻项不限定方向，单项与常量数组都符合条件。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
