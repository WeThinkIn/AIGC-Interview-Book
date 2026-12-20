# 2121. 相同元素的间隔之和

[力扣中国站原题](https://leetcode.cn/problems/intervals-between-identical-elements/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

对每个位置，计算它与其他相同元素之间的下标距离总和。

## 两次扫描累加同值下标的距离

正向扫描时按元素值维护出现次数和下标和，结算左侧贡献。反向扫描以同样方式结算右侧贡献。

## 为什么成立

在同一侧，所有下标差的符号相同，可以先把差求和再取绝对值。两次扫描覆盖了当前下标以外的所有同值位置。

## Python 3 实现

```python
class Solution:
    def getDistances(self, arr):
        out = [0] * len(arr)
        for indices in (range(len(arr)), range(len(arr) - 1, -1, -1)):
            seen = {}
            for i in indices:
                value = arr[i]
                count, total = seen.get(value, (0, 0))
                out[i] += abs(i * count - total)
                seen[value] = (count + 1, total + i)
        return out
```

时间为 O(n)，辅助空间为 O(d)，d 为不同值个数。

## 边界与验证

每轮都在结算后登记当前位置，左右两轮重新建表，只有一次出现的数字贡献为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
