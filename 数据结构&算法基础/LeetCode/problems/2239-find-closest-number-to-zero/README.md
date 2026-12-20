# 2239. 找到最接近 0 的数字

[力扣中国站原题](https://leetcode.cn/problems/find-closest-number-to-zero/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

返回数组里距离零最近的数，等距时选较大的那个。

## 按绝对值和正负号更新最优值

保存目前最接近零的值，遇到绝对值更小的数就替换。绝对值相同且符号相反时优先保留正数。

## 为什么成立

距离由绝对值决定，非零的同距候选只有一正一负两个。每步更新都保留当前前缀中按这两个条件排序的首项。

## Python 3 实现

```python
class Solution:
    def findClosestNumber(self, nums):
        best = nums[0]
        for x in nums:
            if abs(x) < abs(best) or x == -best and x > 0:
                best = x
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

数组中有零时没有其他值可以击败它，只有负数时选择绝对值最小的负数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
