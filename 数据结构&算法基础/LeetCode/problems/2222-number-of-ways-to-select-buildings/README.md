# 2222. 选择建筑的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-select-buildings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

按原顺序选择三栋建筑，相邻所选建筑类型必须不同，求选择方式数。

## 固定中间建筑后分别选择左右两端

预先统计两类建筑总数，再从左到右维护当前建筑左侧两类数量。若中间为零，就把左右两侧一的数量相乘，反之亦然。

## 为什么成立

合法组合只有零一零和一零一两种。选定中间位置后，左右选择互不影响，每个三元组又只有一个中间位置，因此可以直接累加乘积。

## Python 3 实现

```python
class Solution:
    def numberOfWays(self, s):
        zeros = s.count("0")
        ones = len(s) - zeros
        left0 = left1 = total = 0
        for x in s:
            if x == "0":
                total += left1 * (ones - left1)
                left0 += 1
            else:
                total += left0 * (zeros - left0)
                left1 += 1
        return total
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

数组两端必有一侧数量为零，不会产生额外贡献。全部同类型时结果为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
