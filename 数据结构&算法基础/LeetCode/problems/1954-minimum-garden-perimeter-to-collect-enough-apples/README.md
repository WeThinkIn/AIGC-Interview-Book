# 1954. 收集足够苹果的最小花园周长

[力扣中国站原题](https://leetcode.cn/problems/minimum-garden-perimeter-to-collect-enough-apples/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

每个整数格点的苹果数为其到原点的曼哈顿距离，求含足够苹果的轴对齐中心正方形的最小周长。

## 按坐标分别求和并二分正方形半边长

设半边长为 r，一条坐标轴上绝对值之和为 r(r+1)，另一坐标可取 2r+1 个值。两轴贡献相同，得到总数公式后用倍增和二分定位最小 r。

## 为什么成立

每个格点的两个坐标贡献相互独立，分开求和不会重复或遗漏。随着半边长增加，苹果总数在新增整数边界时严格增加，所以最小可行边界可用整数二分找到。

## Python 3 实现

```python
class Solution:
    def minimumPerimeter(self, neededApples):
        def count(r):
            return 2 * r * (r + 1) * (2 * r + 1)

        lo, hi = 0, 1
        while count(hi) < neededApples:
            hi *= 2
        while lo < hi:
            mid = (lo + hi) // 2
            if count(mid) >= neededApples:
                hi = mid
            else:
                lo = mid + 1
        return lo * 8
```

时间为 O(log A)，A 为所需苹果数，辅助空间为 O(1)。

## 边界与验证

边界上的苹果也计入。边长为 2r，周长为 8r。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
