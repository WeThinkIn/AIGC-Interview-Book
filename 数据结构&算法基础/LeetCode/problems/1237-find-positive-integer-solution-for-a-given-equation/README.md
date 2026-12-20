# 1237. 找出给定方程的正整数解

[力扣中国站原题](https://leetcode.cn/problems/find-positive-integer-solution-for-a-given-equation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

对两个正整数参数都严格递增、返回正整数的函数，找出函数值等于 z 的全部正整数对。

## 从有序函数表的右上角排除整行或整列

从 x 为一、y 为 z 的位置开始。函数值偏小时增加 x，偏大时减小 y，相等时记录答案并同时移动两个坐标。

## 为什么成立

正整数值每前进一步至少增加一，所以 f(x,y) 不小于 x+y−1，解中两个参数都不超过 z。当前角点偏小则该行剩余位置都偏小，偏大则该列剩余位置都偏大。

## Python 3 实现

```python
class Solution:
    def findSolution(self, customfunction, z):
        x, y = 1, z
        out = []
        while x <= z and y >= 1:
            value = customfunction.f(x, y)
            if value == z:
                out.append([x, y])
                x += 1
                y -= 1
            elif value < z:
                x += 1
            else:
                y -= 1
        return out
```

时间为 O(z) 次调用，辅助空间为 O(1) 不计输出。

## 边界与验证

相等时同一行或同一列不存在第二个解。只用传入的函数接口，不需要知道其具体表达式。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 双指针 · 二分查找 · 交互

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
