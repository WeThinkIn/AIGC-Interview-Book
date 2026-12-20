# LCR 161. 连续天数的最高销售额

[力扣中国站原题](https://leetcode.cn/problems/lian-xu-zi-shu-zu-de-zui-da-he-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

找出非空连续子数组的最大元素和。

## 只保留以当前位置结尾的最佳和

读到 x 时，要么延长前一段，要么从 x 重新开始。如果上一段的最佳和不大于零，带上它不会使未来结果更好，直接丢掉。

## 为什么成立

所有在当前位置结束的非空区间都来自上述两类。取较大者保留局部最优，再在所有右端点之间取最大值，即为全局最优。

## Python 3 实现

```python
class Solution:
    def maxSales(self, nums: list[int]) -> int:
        best = nums[0]
        total = 0
        for value in nums:
            total = value if total <= 0 else total + value
            if total > best:
                best = total
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

用首元素初始化答案。若全是负数，把答案初始化为零就相当于非法选择空区间。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 分治 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
