# 1899. 合并若干三元组以形成目标三元组

[力扣中国站原题](https://leetcode.cn/problems/merge-triplets-to-form-target-triplet/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

重复按坐标取两个三元组的最大值，判断能否得到目标三元组。

## 排除会超过目标的三元组，再检查三个坐标

跳过任意坐标已经超出目标的输入。对剩余三元组标记它能否提供每个目标坐标，三项都出现即可成功。

## 为什么成立

逐坐标取最大值只会使数值增加，所以有超限坐标的三元组不能参与。其余三元组合并不会超限，若每个坐标都有人达到对应目标，合并后必然恰好等于目标。

## Python 3 实现

```python
class Solution:
    def mergeTriplets(self, triplets, target):
        a, b, c = target
        x = y = z = False
        for u, v, w in triplets:
            if u <= a and v <= b and w <= c:
                x |= u == a
                y |= v == b
                z |= w == c
                if x and y and z:
                    return True
        return False
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

同一个三元组可以同时提供多个坐标。已经存在目标时无需额外操作。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
