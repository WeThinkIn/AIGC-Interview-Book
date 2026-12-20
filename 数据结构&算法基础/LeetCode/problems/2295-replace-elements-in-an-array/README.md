# 2295. 替换数组中的元素

[力扣中国站原题](https://leetcode.cn/problems/replace-elements-in-an-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

依次把当前数组中的指定值换成另一个尚未出现的值，返回所有替换后的数组。

## 维护当前数值到唯一位置的映射

先为每个初始值记录下标。每轮从映射中取出并删除旧值，使用同一下标登记新值，再在数组中完成替换。

## 为什么成立

题目保证各值互不相同且新值尚不存在，所以当前值与下标始终一一对应。单次更新只改变一个位置，其他映射仍然正确。

## Python 3 实现

```python
class Solution:
    def arrayChange(self, nums, operations):
        pos = {x: i for i, x in enumerate(nums)}
        for x, y in operations:
            i = pos.pop(x)
            pos[y] = i
            nums[i] = y
        return nums
```

时间为 O(n + q)，辅助空间为 O(n)。

## 边界与验证

同一位置可能反复被修改，需要使用最新映射。该实现直接修改输入数组。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
