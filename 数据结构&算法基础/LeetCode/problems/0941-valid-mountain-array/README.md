# 941. 有效的山脉数组

[力扣中国站原题](https://leetcode.cn/problems/valid-mountain-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

判断数组是否先严格上升再严格下降，两段都必须非空。

## 分别扫描严格上坡和下坡

先走完最长上升前缀，确认峰顶不在边界，再沿严格下降的相邻元素走到底。

## 为什么成立

合法山峰的位置只能是第一次无法继续上升的位置，之后必须全部严格下降。

## Python 3 实现

```python
class Solution:
    def validMountainArray(self, arr):
        n = len(arr)
        i = 0
        while i + 1 < n and arr[i] < arr[i + 1]:
            i += 1
        if i == 0 or i == n - 1:
            return False
        while i + 1 < n and arr[i] > arr[i + 1]:
            i += 1
        return i == n - 1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

长度小于三、相同的相邻元素或只有单向变化都无法通过检查。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
