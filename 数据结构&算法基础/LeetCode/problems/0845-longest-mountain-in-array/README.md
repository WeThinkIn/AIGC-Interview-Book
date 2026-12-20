# 845. 数组中的最长山脉

[力扣中国站原题](https://leetcode.cn/problems/longest-mountain-in-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

找先严格上升再严格下降的最长连续山形区间。

## 分开累计上升边与下降边

记录当前上坡与下坡的边数。已经下坡又遇上升时从谷底重新统计，同值时清空。只有出现下坡且之前有上升时才更新答案。

## 为什么成立

一个有效山形由两段非空的异向单调边组成。每个可能的右端点在下坡时被考虑，计数器保留能到达这里的最长上坡与完整后续下坡。

## Python 3 实现

```python
class Solution:
    def longestMountain(self, arr):
        up = down = best = 0
        for i in range(1, len(arr)):
            if arr[i] > arr[i - 1]:
                if down:
                    up = down = 0
                up += 1
            elif arr[i] < arr[i - 1] and up:
                down += 1
                best = max(best, up + down + 1)
            else:
                up = down = 0
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

答案按元素个数计算，需要在两段边数和上加一。只有一侧坡度时不成立。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 动态规划 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
