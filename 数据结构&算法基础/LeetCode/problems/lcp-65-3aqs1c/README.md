# LCP 65. 舒适的湿度

[力扣中国站原题](https://leetcode.cn/problems/3aqs1c/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

可把每条调节指令改成增加或减少，求能让所有连续指令段造成的最大绝对变化最小的选择。

## 二分前缀和的极差，位集合维护可达湿度

一个序列的最大绝对子段和等于前缀和最大值减最小值。给定候选极差 D，可以整体平移所有前缀和，将起点设为区间 [0,D] 中任意整数。每步左移或右移位集合，再丢掉越界的位置。

## 为什么成立

可行序列能整体平移进区间，反过来区间中的任一可达轨迹都给出合法正负号。可行性随 D 增大而保持。每次朝零的方向走能让所有前缀留在 [−U,U]，其中 U 是最大步长，所以二分上界为 2U。

## Python 3 实现

```python
class Solution:
    def unSuitability(self, operate):
        def feasible(width):
            limit = (1 << (width + 1)) - 1
            states = limit
            for x in operate:
                states = ((states << x) | (states >> x)) & limit
                if not states:
                    return False
            return True

        lo = max(operate)
        hi = 2 * lo
        while lo < hi:
            mid = (lo + hi) // 2
            if feasible(mid):
                hi = mid
            else:
                lo = mid + 1
        return lo
```

时间为 O(n log(U+1)·⌈U/w⌉) 字操作，辅助空间为 O(U) 位。

## 边界与验证

初始位集合必须包含整个区间，只从 0 出发会排除先下降再上升的最优方案。w 为机器字长。

本地通过 2 组公开输入和 121 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
